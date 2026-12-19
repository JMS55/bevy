use super::{LightGridVisualization, SolariLighting};
use crate::scene::{RaytracingSceneBindings, RaytracingSceneNeedsPreviousFrameData};
#[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
use bevy_anti_alias::dlss::{
    Dlss, DlssRayReconstructionFeature, ViewDlssRayReconstructionTextures,
};
use bevy_camera::MainPassResolutionOverride;
use bevy_diagnostic::FrameCount;
#[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
use bevy_ecs::query::Has;
use bevy_ecs::{
    component::Component,
    entity::Entity,
    system::{Commands, Query, Res},
};
#[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
use bevy_image::ToExtents;
use bevy_math::UVec2;
use bevy_render::{
    camera::ExtractedCamera,
    render_resource::{Buffer, BufferDescriptor, BufferInitDescriptor, BufferUsages},
    renderer::{RenderDevice, RenderQueue},
};
#[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
use bevy_render::{
    render_resource::{
        TextureDescriptor, TextureDimension, TextureFormat, TextureUsages, TextureViewDescriptor,
    },
    texture::CachedTexture,
};
use bytemuck::{Pod, Zeroable};

/// Size of the `LightSample` shader struct in bytes.
const LIGHT_SAMPLE_STRUCT_SIZE: u64 = 8;

/// Size of the `ResolvedLightSamplePacked` shader struct in bytes.
const RESOLVED_LIGHT_SAMPLE_STRUCT_SIZE: u64 = 32;

/// Size of the `Reservoir` shader struct in bytes.
const RESERVOIR_STRUCT_SIZE: u64 = 48;

pub const LIGHT_TILE_BLOCKS: u64 = 128;
pub const LIGHT_TILE_SAMPLES_PER_BLOCK: u64 = 1024;

/// Amount of entries in the world cache (must be a power of 2, and >= 2^10)
pub const WORLD_CACHE_SIZE: u64 = 2u64.pow(20);
/// Sum of per-cell field sizes in `WorldCache`. Keep in sync with `realtime/bindings.wesl`.
const WORLD_CACHE_ENTRY_SIZE: u64 = 84;
/// Size of the fixed `b` array (`array<u32, WORLD_CACHE_SIZE / 1024>`).
const WORLD_CACHE_B_SIZE: u64 = (WORLD_CACHE_SIZE / 1024) * size_of::<u32>() as u64;
/// Offset of `active_cells_count`.
pub const WORLD_CACHE_ACTIVE_CELLS_COUNT_OFFSET: u64 =
    WORLD_CACHE_SIZE * WORLD_CACHE_ENTRY_SIZE + WORLD_CACHE_B_SIZE;
/// The buffer ends with `active_cells_count`, `next_update_key` and `first_update_slot`.
/// Must stay under wgpu's default `max_storage_buffer_binding_size` (128 MiB or 2^27 bytes).
pub const WORLD_CACHE_BUFFER_SIZE: u64 =
    (WORLD_CACHE_ACTIVE_CELLS_COUNT_OFFSET + 3 * size_of::<u32>() as u64).next_multiple_of(16);

/// Amount of cells in the light grid (must be a power of 2, and a multiple of 256).
pub const LIGHT_GRID_SIZE: u64 = 2u64.pow(16);
/// Sum of the per-cell field sizes at the start of `LightGrid` (checksums, life, both lists,
/// bounds). Keep the whole layout in sync with `LightGrid` in `realtime/bindings.wesl`.
const LIGHT_GRID_ENTRY_SIZE: u64 = 40;
/// Offset of the counters: `pool_used`, `live_cells`, `overflowed_cells`, `failed_queries`,
/// `used_light_count`, `big_light_count`, and padding. Cleared every frame.
pub const LIGHT_GRID_COUNTERS_OFFSET: u64 = LIGHT_GRID_SIZE * LIGHT_GRID_ENTRY_SIZE;
/// Size of the counters.
pub const LIGHT_GRID_COUNTERS_SIZE: u64 = 8 * size_of::<u32>() as u64;
/// Amount of u32s the light grid's cell lists can hold in total.
pub const LIGHT_GRID_POOL_CAPACITY: u64 = 2u64.pow(23);
/// Amount of points presampled on lights each frame, see `PerLightSamples`.
pub const PER_LIGHT_SAMPLES_CAPACITY: u64 = 2u64.pow(18);
/// Size of the `LightBounds` shader struct in bytes.
const LIGHT_BOUNDS_STRUCT_SIZE: u64 = 48;
/// Lights `LightGrid::light_bounds` and the per-light arrays hold (light ids are 16 bits).
const LIGHT_CAPACITY: u64 = 65536;
/// Offset of `LightGrid::light_used_bits`, followed by `light_usage`, both cleared every frame.
pub const LIGHT_USED_OFFSET: u64 = LIGHT_GRID_COUNTERS_OFFSET
    + LIGHT_GRID_COUNTERS_SIZE
    // live cell list, lookup, touched
    + LIGHT_GRID_SIZE * (4 + 16 + 4)
    // split_accum, split_state
    + LIGHT_GRID_SIZE * 2 * 4
    + LIGHT_GRID_SIZE * 16
    // pool, presampled points, light bounds
    + LIGHT_GRID_POOL_CAPACITY * 4
    + PER_LIGHT_SAMPLES_CAPACITY * (LIGHT_SAMPLE_STRUCT_SIZE + RESOLVED_LIGHT_SAMPLE_STRUCT_SIZE)
    + LIGHT_CAPACITY * LIGHT_BOUNDS_STRUCT_SIZE;
/// Size of `light_used_bits` and `light_usage`.
pub const LIGHT_USED_CLEAR_SIZE: u64 = LIGHT_CAPACITY / 32 * 4 + LIGHT_CAPACITY * 4;
const LIGHT_GRID_BUFFER_SIZE: u64 = LIGHT_USED_OFFSET
    + LIGHT_USED_CLEAR_SIZE
    // light slots, used lights, point offsets (one past the light capacity, padded), big lights
    + LIGHT_CAPACITY * 4 * 2
    + (LIGHT_CAPACITY + 4) * 4
    + 1024 * 4;

/// GPU representation of the user-configurable [`SolariLighting`] settings, plus
/// per-frame state.
///
/// Field order and types must match the `SolariLightingSettings` struct in
/// `realtime_bindings.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SolariLightingUniforms {
    confidence_weight_cap: f32,
    primary_local_light_samples: u32,
    secondary_local_light_samples: u32,
    max_bounces: u32,
    world_cache_max_temporal_samples: f32,
    world_cache_local_light_sample_count: u32,
    world_cache_max_gi_ray_distance: f32,
    world_cache_cell_updates_soft_target: u32,
    world_cache_position_base_cell_size: f32,
    world_cache_position_lod_scale: f32,
    frame_rng: u32,
    reset: u32,
    directional_light_count: u32,
    light_grid_base_cell_size: f32,
    light_grid_position_lod_scale: f32,
    light_grid_contribution_threshold: f32,
    light_grid_global_candidate_fraction: f32,
    light_grid_visualization: u32,
    light_grid_max_lights_per_cell: u32,
    light_grid_weight_ratio_cap: f32,
    light_grid_frame: u32,
    light_grid_rebuild_interval: u32,
    light_grid_sun_split: u32,
    _padding0: u32,
}

impl SolariLightingUniforms {
    fn new(
        settings: &SolariLighting,
        frame_count: u32,
        force_reset: bool,
        directional_light_count: u32,
    ) -> Self {
        Self {
            confidence_weight_cap: settings.confidence_weight_cap,
            primary_local_light_samples: settings.primary_local_light_samples,
            secondary_local_light_samples: settings.secondary_local_light_samples,
            max_bounces: settings.max_bounces,
            world_cache_max_temporal_samples: settings.world_cache_max_temporal_samples,
            world_cache_local_light_sample_count: settings.world_cache_local_light_sample_count,
            world_cache_max_gi_ray_distance: settings.world_cache_max_gi_ray_distance,
            world_cache_cell_updates_soft_target: settings.world_cache_cell_updates_soft_target,
            world_cache_position_base_cell_size: settings.world_cache_position_base_cell_size,
            world_cache_position_lod_scale: settings.world_cache_position_lod_scale,
            frame_rng: frame_count.wrapping_mul(5782582),
            reset: (settings.reset || force_reset) as u32,
            directional_light_count,
            light_grid_base_cell_size: settings.light_grid_base_cell_size,
            light_grid_position_lod_scale: settings.light_grid_position_lod_scale,
            light_grid_contribution_threshold: settings.light_grid_contribution_threshold,
            light_grid_global_candidate_fraction: settings.light_grid_global_candidate_fraction,
            light_grid_visualization: match settings.light_grid_visualization {
                LightGridVisualization::None => 0,
                LightGridVisualization::Cells => 1,
                LightGridVisualization::LightsPerCell => 2,
            },
            light_grid_max_lights_per_cell: settings.light_grid_max_lights_per_cell,
            light_grid_weight_ratio_cap: settings.light_grid_weight_ratio_cap,
            light_grid_frame: frame_count,
            light_grid_rebuild_interval: settings.light_grid_rebuild_interval,
            light_grid_sun_split: settings.light_grid_sun_split as u32,
            _padding0: 0,
        }
    }
}

/// Declares to the raytracing scene whether any view needs last frame's TLAS and light ids.
pub fn setup_raytracing_scene_needs_previous_frame_data(
    views: Query<&SolariLighting>,
    needs_previous_frame_data: Option<Res<RaytracingSceneNeedsPreviousFrameData>>,
    mut commands: Commands,
) {
    let restir_used = views.iter().any(|solari_lighting| solari_lighting.restir);
    match (restir_used, needs_previous_frame_data.is_some()) {
        (true, false) => commands.insert_resource(RaytracingSceneNeedsPreviousFrameData),
        (false, true) => commands.remove_resource::<RaytracingSceneNeedsPreviousFrameData>(),
        _ => {}
    }
}

/// Internal rendering resources used for Solari lighting.
#[derive(Component)]
pub struct SolariLightingResources {
    pub constants: Buffer,
    pub light_tile_samples: Buffer,
    pub light_tile_resolved_samples: Buffer,
    pub reservoirs: Option<SolariReservoirBuffers>,
    pub world_cache: Buffer,
    pub world_cache_active_cells_dispatch: Buffer,
    pub light_grid_build_dispatch: Buffer,
    pub light_grid: Buffer,
    pub view_size: UVec2,
}

pub struct SolariReservoirBuffers {
    pub a: Buffer,
    pub b: Buffer,
}

pub fn prepare_solari_lighting_resources(
    #[cfg(any(not(feature = "dlss"), feature = "force_disable_dlss"))] query: Query<(
        Entity,
        &ExtractedCamera,
        &SolariLighting,
        Option<&SolariLightingResources>,
        Option<&MainPassResolutionOverride>,
    )>,
    #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))] query: Query<(
        Entity,
        &ExtractedCamera,
        &SolariLighting,
        Option<&SolariLightingResources>,
        Option<&MainPassResolutionOverride>,
        Has<Dlss<DlssRayReconstructionFeature>>,
    )>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    frame_count: Res<FrameCount>,
    scene_bindings: Res<RaytracingSceneBindings>,
    mut commands: Commands,
) {
    for query_item in &query {
        #[cfg(any(not(feature = "dlss"), feature = "force_disable_dlss"))]
        let (entity, camera, solari_lighting, solari_lighting_resources, resolution_override) =
            query_item;
        #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
        let (
            entity,
            camera,
            solari_lighting,
            solari_lighting_resources,
            resolution_override,
            has_dlss_rr,
        ) = query_item;

        let Some(mut view_size) = camera.physical_viewport_size else {
            continue;
        };
        if let Some(MainPassResolutionOverride(resolution_override)) = resolution_override {
            view_size = *resolution_override;
        }

        let reusable = solari_lighting_resources.filter(|r| {
            r.view_size == view_size && r.reservoirs.is_some() == solari_lighting.restir
        });
        let uniforms = SolariLightingUniforms::new(
            solari_lighting,
            frame_count.0,
            reusable.is_none(),
            scene_bindings.directional_light_count(),
        );

        if let Some(solari_lighting_resources) = reusable {
            // The constants uniform can change every frame, so always upload it.
            render_queue.write_buffer(
                &solari_lighting_resources.constants,
                0,
                bytemuck::bytes_of(&uniforms),
            );
            continue;
        }

        let constants = render_device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("solari_lighting_constants"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        });

        let light_tile_samples = render_device.create_buffer(&BufferDescriptor {
            label: Some("solari_lighting_light_tile_samples"),
            size: LIGHT_TILE_BLOCKS * LIGHT_TILE_SAMPLES_PER_BLOCK * LIGHT_SAMPLE_STRUCT_SIZE,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let light_tile_resolved_samples = render_device.create_buffer(&BufferDescriptor {
            label: Some("solari_lighting_light_tile_resolved_samples"),
            size: LIGHT_TILE_BLOCKS
                * LIGHT_TILE_SAMPLES_PER_BLOCK
                * RESOLVED_LIGHT_SAMPLE_STRUCT_SIZE,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let reservoirs = solari_lighting.restir.then(|| {
            let reservoirs_buffer = |name| {
                render_device.create_buffer(&BufferDescriptor {
                    label: Some(name),
                    size: (view_size.x * view_size.y) as u64 * RESERVOIR_STRUCT_SIZE,
                    usage: BufferUsages::STORAGE,
                    mapped_at_creation: false,
                })
            };
            SolariReservoirBuffers {
                a: reservoirs_buffer("solari_lighting_reservoirs_a"),
                b: reservoirs_buffer("solari_lighting_reservoirs_b"),
            }
        });

        let world_cache = render_device.create_buffer(&BufferDescriptor {
            label: Some("solari_lighting_world_cache"),
            size: WORLD_CACHE_BUFFER_SIZE,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let world_cache_active_cells_dispatch = render_device.create_buffer(&BufferDescriptor {
            label: Some("solari_lighting_world_cache_active_cells_dispatch"),
            size: size_of::<[u32; 3]>() as u64,
            usage: BufferUsages::INDIRECT | BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let light_grid_build_dispatch = render_device.create_buffer(&BufferDescriptor {
            label: Some("solari_lighting_light_grid_build_dispatch"),
            size: size_of::<[u32; 3]>() as u64,
            usage: BufferUsages::INDIRECT | BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let light_grid = render_device.create_buffer(&BufferDescriptor {
            label: Some("solari_lighting_light_grid"),
            size: LIGHT_GRID_BUFFER_SIZE,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        commands.entity(entity).insert(SolariLightingResources {
            constants,
            light_tile_samples,
            light_tile_resolved_samples,
            reservoirs,
            world_cache,
            world_cache_active_cells_dispatch,
            light_grid_build_dispatch,
            light_grid,
            view_size,
        });

        #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
        if has_dlss_rr {
            let diffuse_albedo = render_device.create_texture(&TextureDescriptor {
                label: Some("solari_lighting_diffuse_albedo"),
                size: view_size.to_extents(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING,
                view_formats: &[],
            });
            let diffuse_albedo_view = diffuse_albedo.create_view(&TextureViewDescriptor::default());

            let specular_albedo = render_device.create_texture(&TextureDescriptor {
                label: Some("solari_lighting_specular_albedo"),
                size: view_size.to_extents(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING,
                view_formats: &[],
            });
            let specular_albedo_view =
                specular_albedo.create_view(&TextureViewDescriptor::default());

            let normal_roughness = render_device.create_texture(&TextureDescriptor {
                label: Some("solari_lighting_normal_roughness"),
                size: view_size.to_extents(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba16Float,
                usage: TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING,
                view_formats: &[],
            });
            let normal_roughness_view =
                normal_roughness.create_view(&TextureViewDescriptor::default());

            let dlss_rr_depth = render_device.create_texture(&TextureDescriptor {
                label: Some("solari_lighting_dlss_rr_depth"),
                size: view_size.to_extents(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::R32Float,
                usage: TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING,
                view_formats: &[],
            });
            let dlss_rr_depth_view = dlss_rr_depth.create_view(&TextureViewDescriptor::default());

            let specular_motion_vectors = render_device.create_texture(&TextureDescriptor {
                label: Some("solari_lighting_specular_motion_vectors"),
                size: view_size.to_extents(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rg16Float,
                usage: TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING,
                view_formats: &[],
            });
            let specular_motion_vectors_view =
                specular_motion_vectors.create_view(&TextureViewDescriptor::default());

            commands
                .entity(entity)
                .insert(ViewDlssRayReconstructionTextures {
                    diffuse_albedo: CachedTexture {
                        texture: diffuse_albedo,
                        default_view: diffuse_albedo_view,
                    },
                    specular_albedo: CachedTexture {
                        texture: specular_albedo,
                        default_view: specular_albedo_view,
                    },
                    normal_roughness: CachedTexture {
                        texture: normal_roughness,
                        default_view: normal_roughness_view,
                    },
                    depth: CachedTexture {
                        texture: dlss_rr_depth,
                        default_view: dlss_rr_depth_view,
                    },
                    specular_motion_vectors: CachedTexture {
                        texture: specular_motion_vectors,
                        default_view: specular_motion_vectors_view,
                    },
                });
        }
    }
}
