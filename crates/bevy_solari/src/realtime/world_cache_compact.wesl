import constants::WORLD_CACHE_SIZE;
import package::realtime::world_cache_query::{WORLD_CACHE_EMPTY_CELL, WORLD_CACHE_LIFE_OFFSET};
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

/// Every invocation handles the 4 consecutive cells that share a `life` element.
const CELLS_PER_INVOCATION: u32 = 4u;
const INVOCATIONS_PER_BLOCK: u32 = 256u;
const BLOCK_COUNT: u32 = WORLD_CACHE_SIZE / 1024u;
const BLOCKS_PER_INVOCATION: u32 = 1024u / INVOCATIONS_PER_BLOCK;

/// Lowest bit of each of the 4 lifetimes in a `life` element
const LIFE_LOW_BITS: u32 = 0x01010101u;

// Subgroups have at least 4 invocations
var<workgroup> subgroup_sums: array<vec2<u32>, INVOCATIONS_PER_BLOCK / 4u>;

struct Subgroup {
    @builtin(subgroup_id) id: u32,
    @builtin(subgroup_invocation_id) invocation_id: u32,
    @builtin(subgroup_size) size: u32,
    @builtin(num_subgroups) count: u32,
}

/// Index of the invocation in the workgroup, ordered by subgroup, so that prefix sums over it can use subgroup ops.
/// `local_invocation_index` can't be used, as its mapping to subgroups is unspecified.
fn scan_index(subgroup: Subgroup) -> u32 {
    return subgroup.id * subgroup.size + subgroup.invocation_id;
}

/// Sets the lowest bit of each nonzero lifetime.
fn nonzero_lives(lives: u32) -> u32 {
    // Adding 127 to the low 7 bits of a lifetime carries into its high bit, unless they are all 0
    let low_7_bits = 127u * LIFE_LOW_BITS;
    return ((((lives & low_7_bits) + low_7_bits) | lives) >> 7u) & LIFE_LOW_BITS;
}

/// Ages all cells, and counts how many are still alive per block.
@compute @workgroup_size(INVOCATIONS_PER_BLOCK, 1, 1)
fn decay_world_cache(@builtin(workgroup_id) block: vec3<u32>, subgroup: Subgroup) {
    let index = block.x * INVOCATIONS_PER_BLOCK + scan_index(subgroup);

    var lives = world_cache.life[index];
    var live = nonzero_lives(lives);
    if live != 0u {
        // Subtract 1 from every live cell at once
        lives -= live;
        var dead = live & ~nonzero_lives(lives ^ (WORLD_CACHE_LIFE_OFFSET * LIFE_LOW_BITS));
        if bool(constants.reset) { dead = live; }
        live &= ~dead;
        world_cache.life[index] = lives & (live * 255u);

        while dead != 0u {
            let cell_id = index * CELLS_PER_INVOCATION + firstTrailingBit(dead) / 8u;
            world_cache.checksums[cell_id] = WORLD_CACHE_EMPTY_CELL;
            world_cache.radiance[cell_id] = vec4(0.0);
            world_cache.luminance_deltas[cell_id] = 0.0;
            dead &= dead - 1u;
        }
    }

    let subgroup_live_cells = subgroupAdd(countOneBits(live));
    if subgroup.invocation_id == 0u { subgroup_sums[subgroup.id].x = subgroup_live_cells; }
    workgroupBarrier();
    if subgroup.id == 0u && subgroup.invocation_id == 0u {
        var live_cells = 0u;
        for (var i = 0u; i < subgroup.count; i++) { live_cells += subgroup_sums[i].x; }
        world_cache.block_cell_counts[block.x] = live_cells;
    }
}

/// Writes out the live cells in ascending order. Every workgroup sums the counts of all earlier
/// blocks itself, which is cheaper than another dispatch to scan them.
@compute @workgroup_size(INVOCATIONS_PER_BLOCK, 1, 1)
fn compact_world_cache(@builtin(workgroup_id) block: vec3<u32>, subgroup: Subgroup) {
    let invocation = scan_index(subgroup);
    let index = block.x * INVOCATIONS_PER_BLOCK + invocation;
    var live = nonzero_lives(world_cache.life[index]);

    // x: live cells in this block, y: live cells in earlier blocks
    var live_cells = vec2(countOneBits(live), 0u);
    for (var i = 0u; i < BLOCKS_PER_INVOCATION; i++) {
        let other_block = invocation * BLOCKS_PER_INVOCATION + i;
        if other_block < block.x { live_cells.y += world_cache.block_cell_counts[other_block]; }
    }

    var compacted_index = subgroupExclusiveAdd(live_cells.x);
    let subgroup_sum = subgroupAdd(live_cells);
    if subgroup.invocation_id == 0u { subgroup_sums[subgroup.id] = subgroup_sum; }
    workgroupBarrier();
    for (var i = 0u; i < subgroup.count; i++) {
        if i < subgroup.id { compacted_index += subgroup_sums[i].x; }
        compacted_index += subgroup_sums[i].y;
    }

    while live != 0u {
        world_cache.active_cell_indices[compacted_index] = index * CELLS_PER_INVOCATION + firstTrailingBit(live) / 8u;
        live &= live - 1u;
        compacted_index += 1u;
    }

    if block.x == BLOCK_COUNT - 1u && invocation == INVOCATIONS_PER_BLOCK - 1u {
        let active_cell_count = compacted_index;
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
