import constants::WORLD_CACHE_SIZE;
import package::realtime::world_cache_query::WORLD_CACHE_EMPTY_CELL;
import package::realtime::bindings::{
    constants,
    world_cache,
};

enable wgpu_ray_query;

struct DispatchIndirectArgs {
    x: u32,
    y: u32,
    z: u32,
}

@group(2) @binding(0) var<storage, read_write> world_cache_active_cells_dispatch: DispatchIndirectArgs;

var<workgroup> w1: array<u32, 1024u>;
var<workgroup> w2: array<u32, 1024u>;

// Decay and local compaction share a dispatch. Retain the old entry point
// only to run against the existing host-side dispatch sequence.
@compute @workgroup_size(1)
fn decay_world_cache() {}

@compute @workgroup_size(256)
fn compact_world_cache_single_block(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) t: u32,
) {
    let start = group.x * 1024u + t * 4u;
    var mask = 0u;
    for (var i = 0u; i < 4u; i++) {
        let id = start + i;
        let life = world_cache.life[id];
        if life > 0u {
            let left = select(life - 1u, 0u, bool(constants.reset));
            world_cache.life[id] = left;
            if left == 0u {
                world_cache.checksums[id] = WORLD_CACHE_EMPTY_CELL;
                world_cache.radiance[id] = vec4(0.0);
                world_cache.luminance_deltas[id] = 0.0;
            } else {
                mask |= 1u << i;
            }
        }
    }
    let count = countOneBits(mask);
    w1[t] = count;
    workgroupBarrier();
    if t < 1u { w2[t] = w1[t]; } else { w2[t] = w1[t] + w1[t - 1u]; }
    workgroupBarrier();
    if t < 2u { w1[t] = w2[t]; } else { w1[t] = w2[t] + w2[t - 2u]; }
    workgroupBarrier();
    if t < 4u { w2[t] = w1[t]; } else { w2[t] = w1[t] + w1[t - 4u]; }
    workgroupBarrier();
    if t < 8u { w1[t] = w2[t]; } else { w1[t] = w2[t] + w2[t - 8u]; }
    workgroupBarrier();
    if t < 16u { w2[t] = w1[t]; } else { w2[t] = w1[t] + w1[t - 16u]; }
    workgroupBarrier();
    if t < 32u { w1[t] = w2[t]; } else { w1[t] = w2[t] + w2[t - 32u]; }
    workgroupBarrier();
    if t < 64u { w2[t] = w1[t]; } else { w2[t] = w1[t] + w1[t - 64u]; }
    workgroupBarrier();
    if t < 128u { w1[t] = w2[t]; } else { w1[t] = w2[t] + w2[t - 128u]; }
    let offset = w1[t] - count;
    world_cache.a[group.x * 1024u + t] = (offset << 4u) | mask;
    if t == 255u {
        world_cache.a[group.x * 1024u + 1023u] = offset + count;
    }
}

@compute @workgroup_size(1024, 1, 1)
fn compact_world_cache_blocks(@builtin(local_invocation_index) t: u32) {
    let block_count = WORLD_CACHE_SIZE / 1024u;
    if t == 0u || t >= block_count { w1[t] = 0u; } else { w1[t] = world_cache.a[t * 1024u - 1u]; }; workgroupBarrier();
    if t < 1u { w2[t] = w1[t]; } else { w2[t] = w1[t] + w1[t - 1u]; } workgroupBarrier();
    if t < 2u { w1[t] = w2[t]; } else { w1[t] = w2[t] + w2[t - 2u]; } workgroupBarrier();
    if t < 4u { w2[t] = w1[t]; } else { w2[t] = w1[t] + w1[t - 4u]; } workgroupBarrier();
    if t < 8u { w1[t] = w2[t]; } else { w1[t] = w2[t] + w2[t - 8u]; } workgroupBarrier();
    if t < 16u { w2[t] = w1[t]; } else { w2[t] = w1[t] + w1[t - 16u]; } workgroupBarrier();
    if t < 32u { w1[t] = w2[t]; } else { w1[t] = w2[t] + w2[t - 32u]; } workgroupBarrier();
    if t < 64u { w2[t] = w1[t]; } else { w2[t] = w1[t] + w1[t - 64u]; } workgroupBarrier();
    if t < 128u { w1[t] = w2[t]; } else { w1[t] = w2[t] + w2[t - 128u]; } workgroupBarrier();
    if t < 256u { w2[t] = w1[t]; } else { w2[t] = w1[t] + w1[t - 256u]; } workgroupBarrier();
    if t >= block_count { return; }
    if t < 512u { world_cache.b[t] = w2[t]; } else { world_cache.b[t] = w2[t] + w2[t - 512u]; }
}

@compute @workgroup_size(256)
fn compact_world_cache_write_active_cells(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) t: u32,
) {
    let packed = world_cache.a[group.x * 1024u + t];
    var mask = packed & 15u;
    var dest = (packed >> 4u) + world_cache.b[group.x];
    while mask != 0u {
        world_cache.active_cell_indices[dest] = group.x * 1024u + t * 4u + firstTrailingBit(mask);
        mask &= mask - 1u;
        dest += 1u;
    }
    if group.x == WORLD_CACHE_SIZE / 1024u - 1u && t == 255u {
        let active_cell_count = dest;
        let previous_active_cell_count = world_cache.active_cells_count;
        world_cache.active_cells_count = active_cell_count;

        let max_updates = constants.world_cache_max_cell_updates_per_frame;
        let update_count = min(active_cell_count, max_updates);
        world_cache_active_cells_dispatch = DispatchIndirectArgs((update_count + 63u) / 64u, 1u, 1u);

        var window_start = 0u;
        if active_cell_count > max_updates {
            let rescaled_start = u32(f32(world_cache.update_window_start) * f32(active_cell_count) / max(f32(previous_active_cell_count), 1.0));
            window_start = (rescaled_start + max_updates) % active_cell_count;
        }
        world_cache.update_window_start = window_start;
    }
}
