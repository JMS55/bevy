import package::realtime::bindings::view;

struct LaunchIds {
    global_id: vec3<u32>,
    workgroup_id: vec3<u32>,
}

/// Maps a per-pixel ray generation launch to pixel and "workgroup" (8x8 tile, 8x4 with
/// `WORKGROUP_8X4`) ids. The workgroup picks the light tile NEE samples from.
///
/// With `TILE_SWIZZLE` the launch is (64, tile count): each run of 64 consecutive launch ids covers
/// one 8x8 pixel tile, as a compute workgroup would. Otherwise the launch is (width, height).
fn launch_ids(ray_id: vec3<u32>) -> LaunchIds {
    var ids: LaunchIds;
    @if(TILE_SWIZZLE) {
        let tiles_x = (u32(view.main_pass_viewport.z) + 7u) / 8u;
        let tile = vec2(ray_id.y % tiles_x, ray_id.y / tiles_x);
        ids.global_id = vec3(tile * 8u + vec2(ray_id.x % 8u, ray_id.x / 8u), 0u);
        ids.workgroup_id = vec3(tile, 0u);
    } @else {
        ids.global_id = ray_id;
        @if(WORKGROUP_8X4) {
            ids.workgroup_id = ray_id / vec3(8u, 4u, 1u);
        } @else {
            ids.workgroup_id = ray_id / vec3(8u, 8u, 1u);
        }
    }
    return ids;
}
