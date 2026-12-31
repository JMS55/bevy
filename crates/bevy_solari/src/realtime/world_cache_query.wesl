import constants::WORLD_CACHE_SIZE;
import bevy_pbr::render::rgb9e5::rgb9e5_to_vec3_;
import bevy_pbr::render::utils::{rand_f, rand_vec2f};
import bevy_render::maths::orthonormalize;
import bevy_render::utils::octahedral_encode;
import package::realtime::bindings::{
    world_cache,
    constants,
    WORLD_CACHE_BUCKET_SIZE,
    WORLD_CACHE_RADIANCE_SCALE,
};

enable wgpu_ray_query;

/// Maximum amount of frames a cell can live for without being queried
const WORLD_CACHE_CELL_LIFETIME: u32 = 10u;
/// Number of slots to search for a cell. Slots past the first bucket are only used when all earlier buckets are full.
const WORLD_CACHE_MAX_SEARCH_STEPS: u32 = 64u;
/// log2 of the width in cells of the groups that share a bucket
const WORLD_CACHE_GROUP_BITS: u32 = 1u;
/// log2 of the width in groups of the regions that are stored next to each other
const WORLD_CACHE_REGION_BITS: u32 = 2u;
/// Slots per region
const WORLD_CACHE_REGION_SIZE: u32 = WORLD_CACHE_BUCKET_SIZE << (2u * WORLD_CACHE_REGION_BITS);

/// Marker value for an empty cell
const WORLD_CACHE_EMPTY_CELL: u32 = 0u;
/// Marker for a cell that isn't in the cache
const WORLD_CACHE_CELL_NOT_FOUND: u32 = 0xFFFFFFFFu;

@if(!WORLD_CACHE_NON_ATOMIC_LIFE_BUFFER)
fn query_world_cache(world_position: vec3<f32>, world_normal: vec3<f32>, view_position: vec3<f32>, cell_lifetime: u32, rng: ptr<function, u32>) -> vec3<f32> {
    let cell_size = get_cell_size(world_position, view_position, rng);
    let world_normal_quantized = bitcast<vec3<u32>>(quantize_normal(world_normal));

@if(!NO_JITTER_WORLD_CACHE) {
    // Jitter query point, which essentially blurs the cache a bit so it's not so grid-like
    // https://tomclabault.github.io/blog/2025/regir, jitter_world_position_tangent_plane
    let TBN = orthonormalize(world_normal);
    let offset = (rand_vec2f(rng) * 2.0 - 1.0) * cell_size * 0.5;
    let jittered_world_position = world_position + offset.x * TBN[0] + offset.y * TBN[1];
    let jittered_cell_size = get_cell_size(jittered_world_position, view_position, rng);

    // Only look up cells at the jittered point - don't create new ones
    // Misses fall back to the non-jittered point
    let jittered_position_quantized = bitcast<vec3<u32>>(quantize_position(jittered_world_position, jittered_cell_size));
    let jittered_key = find_cell_slot(
        compute_key(jittered_position_quantized, world_normal_quantized, jittered_cell_size),
        compute_checksum(jittered_position_quantized, world_normal_quantized, jittered_cell_size),
        false,
    );
    if jittered_key != WORLD_CACHE_CELL_NOT_FOUND {
        reset_cell_lifetime(jittered_key, cell_lifetime);
        return get_cell_radiance(jittered_key);
    }
}

    let world_position_quantized = bitcast<vec3<u32>>(quantize_position(world_position, cell_size));
    let base_key = compute_key(world_position_quantized, world_normal_quantized, cell_size);
    let checksum = compute_checksum(world_position_quantized, world_normal_quantized, cell_size);

    let key = find_cell_slot(base_key, checksum, true);
    if key != WORLD_CACHE_CELL_NOT_FOUND {
        // Cache entry already exists - get radiance
        reset_cell_lifetime(key, cell_lifetime);
        return get_cell_radiance(key);
    }

    // Not found - insert into the first empty slot
    for (var i = 0u; i < WORLD_CACHE_MAX_SEARCH_STEPS; i++) {
        let key = search_slot(base_key, i);
        let existing_checksum = atomicLoad(&world_cache.buckets[key / WORLD_CACHE_BUCKET_SIZE].checksums[key % WORLD_CACHE_BUCKET_SIZE]);
        if existing_checksum == checksum {
            // find_cell_slot didn't find this cell, but another thread has since inserted it
            reset_cell_lifetime(key, cell_lifetime);
            return get_cell_radiance(key);
        }
        if existing_checksum != WORLD_CACHE_EMPTY_CELL { continue; }

        let cas = atomicCompareExchangeWeak(&world_cache.buckets[key / WORLD_CACHE_BUCKET_SIZE].checksums[key % WORLD_CACHE_BUCKET_SIZE], WORLD_CACHE_EMPTY_CELL, checksum);
        if cas.exchanged {
            // Cell is empty - initialize it
            reset_cell_lifetime(key, cell_lifetime);
            world_cache.cells[key].world_position = world_position;
            world_cache.cells[key].world_normal = pack2x16unorm(octahedral_encode(world_normal));
            return vec3(0.0);
        }
        if cas.old_value == checksum {
            // Another thread inserted the same cell first
            reset_cell_lifetime(key, cell_lifetime);
            return get_cell_radiance(key);
        }
    }

    return vec3(0.0);
}

/// Without `search_all_buckets`, the search stops at the first bucket with an empty slot. That's faster, but misses the
/// cell if it was inserted while that bucket was full.
@if(!WORLD_CACHE_NON_ATOMIC_LIFE_BUFFER)
fn find_cell_slot(base_key: u32, checksum: u32, search_all_buckets: bool) -> u32 {
    var has_empty_slot = false;
    for (var i = 0u; i < WORLD_CACHE_MAX_SEARCH_STEPS; i++) {
        let key = search_slot(base_key, i);
        let existing_checksum = atomicLoad(&world_cache.buckets[key / WORLD_CACHE_BUCKET_SIZE].checksums[key % WORLD_CACHE_BUCKET_SIZE]);
        if existing_checksum == checksum { return key; }

        has_empty_slot |= existing_checksum == WORLD_CACHE_EMPTY_CELL;
        let is_end_of_bucket = (i + 1u) % WORLD_CACHE_BUCKET_SIZE == 0u;
        if is_end_of_bucket && has_empty_slot && !search_all_buckets { break; }
    }
    return WORLD_CACHE_CELL_NOT_FOUND;
}

/// `base_key` is the first slot of a bucket. Later buckets are each in a different region.
fn search_slot(base_key: u32, i: u32) -> u32 {
    return (base_key ^ ((i / WORLD_CACHE_BUCKET_SIZE) * WORLD_CACHE_REGION_SIZE)) + i % WORLD_CACHE_BUCKET_SIZE;
}

@if(!WORLD_CACHE_NON_ATOMIC_LIFE_BUFFER)
fn get_cell_radiance(key: u32) -> vec3<f32> {
    return rgb9e5_to_vec3_(world_cache.buckets[key / WORLD_CACHE_BUCKET_SIZE].radiance[key % WORLD_CACHE_BUCKET_SIZE]) * WORLD_CACHE_RADIANCE_SCALE;
}

@if(!WORLD_CACHE_NON_ATOMIC_LIFE_BUFFER)
fn reset_cell_lifetime(key: u32, cell_lifetime: u32) {
    @if(!WORLD_CACHE_QUERY_ATOMIC_MAX_LIFETIME)
    atomicStore(&world_cache.life[key], cell_lifetime);
    @else
    atomicMax(&world_cache.life[key], cell_lifetime);
}

fn get_cell_size(world_position: vec3<f32>, view_position: vec3<f32>, rng: ptr<function, u32>) -> f32 {
    let camera_distance = distance(view_position, world_position) / constants.world_cache_position_lod_scale;
    let lod_f = log2(1.0 + camera_distance);
    let lod_fract = fract(lod_f);
    let lod = floor(lod_f) + select(0.0, 1.0, rand_f(rng) < lod_fract * lod_fract * lod_fract);
    return constants.world_cache_position_base_cell_size * exp2(lod);
}

fn quantize_position(world_position: vec3<f32>, quantization_factor: f32) -> vec3<f32> {
    return floor(world_position / quantization_factor + 0.0001);
}

fn quantize_normal(world_normal: vec3<f32>) -> vec3<f32> {
    return floor(world_normal + 0.0001);
}

/// Returns the first slot of the bucket that a cell belongs to.
///
/// Neighboring pixels tend to query neighboring cells, so nearby cells are kept close together in memory. Groups of 2x2x2
/// cells share a bucket, and regions of 4x4x4 groups are spread over 16 consecutive buckets.
fn compute_key(world_position: vec3<u32>, world_normal: vec3<u32>, cell_size: f32) -> u32 {
    let cell = vec3<i32>(bitcast<vec3<f32>>(world_position));
    let region = bitcast<vec3<u32>>(cell >> vec3(WORLD_CACHE_GROUP_BITS + WORLD_CACHE_REGION_BITS));
    var key = pcg_hash(region.x);
    key = pcg_hash(key + region.y);
    key = pcg_hash(key + region.z);
    key = pcg_hash(key + world_normal.x);
    key = pcg_hash(key + world_normal.y);
    key = pcg_hash(key + world_normal.z);
    key = pcg_hash(key + bitcast<u32>(cell_size));

    // Groups on the same axis-aligned surface all get different buckets
    let group = bitcast<vec3<u32>>(cell >> vec3(WORLD_CACHE_GROUP_BITS)) & vec3((1u << WORLD_CACHE_REGION_BITS) - 1u);
    let bucket = (group.x ^ group.z) | ((group.y ^ group.z) << WORLD_CACHE_REGION_BITS);
    return (wrap_key(key) & ~(WORLD_CACHE_REGION_SIZE - 1u)) | (bucket * WORLD_CACHE_BUCKET_SIZE);
}

fn compute_checksum(world_position: vec3<u32>, world_normal: vec3<u32>, cell_size: f32) -> u32 {
    var key = jenkins_hash(world_position.x);
    key = jenkins_hash(key + world_position.y);
    key = jenkins_hash(key + world_position.z);
    key = jenkins_hash(key + world_normal.x);
    key = jenkins_hash(key + world_normal.y);
    key = jenkins_hash(key + world_normal.z);
    key = jenkins_hash(key + bitcast<u32>(cell_size));
    return max(key, 1u); // 0u is reserved for WORLD_CACHE_EMPTY_CELL
}

fn pcg_hash(input: u32) -> u32 {
    let state = input * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// http://burtleburtle.net/bob/hash/integer.html
fn jenkins_hash(input: u32) -> u32 {
    var a = input;
    a = (a + 0x7ed55d16u) + (a << 12u);
    a = (a ^ 0xc761c23cu) ^ (a >> 19u);
    a = (a + 0x165667b1u) + (a << 5u);
    a = (a + 0xd3a2646cu) ^ (a << 9u);
    a = (a + 0xfd7046c5u) + (a << 3u);
    a = (a ^ 0xb55a4f09u) ^ (a >> 16u);
    return a;
}

fn wrap_key(key: u32) -> u32 {
    return key & (u32(WORLD_CACHE_SIZE) - 1u);
}
