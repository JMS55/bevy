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

/// Every invocation handles 8 consecutive cells of a 1024 cell block.
const CELLS_PER_INVOCATION: u32 = 8u;
const INVOCATIONS_PER_BLOCK: u32 = 128u;
const BLOCK_COUNT: u32 = WORLD_CACHE_SIZE / 1024u;
const BLOCKS_PER_INVOCATION: u32 = 1024u / INVOCATIONS_PER_BLOCK;

// Subgroups have at least 4 invocations
var<workgroup> subgroup_totals: array<u32, INVOCATIONS_PER_BLOCK / 4u>;

struct Subgroup {
    @builtin(subgroup_id) id: u32,
    @builtin(subgroup_invocation_id) invocation_id: u32,
    @builtin(subgroup_size) size: u32,
    @builtin(num_subgroups) count: u32,
}

/// Index of the invocation in the workgroup, in the order that `workgroup_scan` sums.
/// `local_invocation_index` can't be used, as its mapping to subgroups is unspecified.
fn scan_index(subgroup: Subgroup) -> u32 {
    return subgroup.id * subgroup.size + subgroup.invocation_id;
}

struct Scan {
    /// Sum over the invocations with a lower `scan_index`
    before: u32,
    /// Sum over the whole workgroup
    total: u32,
}

fn workgroup_scan(value: u32, subgroup: Subgroup) -> Scan {
    var scan = Scan(subgroupExclusiveAdd(value), 0u);
    let subgroup_total = subgroupAdd(value);
    if subgroup.invocation_id == 0u { subgroup_totals[subgroup.id] = subgroup_total; }
    workgroupBarrier();
    for (var i = 0u; i < subgroup.count; i++) {
        if i < subgroup.id { scan.before += subgroup_totals[i]; }
        scan.total += subgroup_totals[i];
    }
    return scan;
}

/// Ages the cells of a block, and records which are still alive:
/// * `a` holds a mask of live cells per invocation, and how many live cells precede it in the block
/// * `b` holds the live cell count per block
@compute @workgroup_size(INVOCATIONS_PER_BLOCK, 1, 1)
fn decay_world_cache(@builtin(workgroup_id) block: vec3<u32>, subgroup: Subgroup) {
    let index = block.x * INVOCATIONS_PER_BLOCK + scan_index(subgroup);

    var live_mask = 0u;
    for (var i = 0u; i < CELLS_PER_INVOCATION; i++) {
        let cell_id = index * CELLS_PER_INVOCATION + i;
        var life = world_cache.life[cell_id];
        if life > 0u {
            life = select(life - 1u, 0u, bool(constants.reset));
            world_cache.life[cell_id] = life;

            if life == 0u {
                world_cache.checksums[cell_id] = WORLD_CACHE_EMPTY_CELL;
                world_cache.radiance[cell_id] = vec4(0.0);
                world_cache.luminance_deltas[cell_id] = 0.0;
            } else {
                live_mask |= 1u << i;
            }
        }
    }

    let live_cells = workgroup_scan(countOneBits(live_mask), subgroup);
    world_cache.a[index] = (live_cells.before << CELLS_PER_INVOCATION) | live_mask;
    if subgroup.id == 0u && subgroup.invocation_id == 0u {
        world_cache.b[block.x] = live_cells.total;
    }
}

/// Writes out the live cells in ascending order. Every workgroup sums the counts of all earlier
/// blocks itself, which is cheaper than another dispatch to scan them.
@compute @workgroup_size(INVOCATIONS_PER_BLOCK, 1, 1)
fn compact_world_cache(@builtin(workgroup_id) block: vec3<u32>, subgroup: Subgroup) {
    let invocation = scan_index(subgroup);
    let index = block.x * INVOCATIONS_PER_BLOCK + invocation;

    var earlier_cells = 0u;
    for (var i = 0u; i < BLOCKS_PER_INVOCATION; i++) {
        let other_block = invocation * BLOCKS_PER_INVOCATION + i;
        if other_block < block.x { earlier_cells += world_cache.b[other_block]; }
    }

    let packed = world_cache.a[index];
    var live_mask = packed & ((1u << CELLS_PER_INVOCATION) - 1u);
    var compacted_index = workgroup_scan(earlier_cells, subgroup).total + (packed >> CELLS_PER_INVOCATION);
    while live_mask != 0u {
        world_cache.active_cell_indices[compacted_index] = index * CELLS_PER_INVOCATION + firstTrailingBit(live_mask);
        live_mask &= live_mask - 1u;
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
