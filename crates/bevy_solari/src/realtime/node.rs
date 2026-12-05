use super::{
    prepare::{
        SolariLightingResources, LIGHT_TILE_BLOCKS, WORLD_CACHE_ACTIVE_CELLS_COUNT_OFFSET,
        WORLD_CACHE_TERMINATE_STATS_OFFSET,
        WORLD_CACHE_SIZE,
    },
    SolariLighting,
};
use crate::experiment::SolariExperiment;
use crate::scene::{AtmosphereBindings, RaytracingSceneBindings};
#[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
use bevy_anti_alias::dlss::ViewDlssRayReconstructionTextures;
use bevy_asset::{load_embedded_asset, AssetServer, Handle};
use bevy_core_pipeline::prepass::{
    PreviousViewData, PreviousViewUniformOffset, PreviousViewUniforms, ViewPrepassTextures,
    MOTION_VECTOR_PREPASS_FORMAT,
};
use bevy_ecs::{prelude::*, resource::Resource, system::Commands};
use bevy_pbr::resources::{AtmosphereTextures, GpuAtmosphere};
use bevy_render::{
    diagnostic::RecordDiagnostics as _,
    render_resource::{
        binding_types::{
            sampler, storage_buffer_sized, texture_2d, texture_depth_2d, texture_storage_2d,
            uniform_buffer, uniform_buffer_sized,
        },
        BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries,
        CachedComputePipelineId, CachedRayTracingPipelineId, ComputePassDescriptor,
        ComputePipeline, ComputePipelineDescriptor, LoadOp, PipelineCache,
        RayTracingPassDescriptor, RayTracingPipeline, RayTracingPipelineDescriptor,
        RenderPassDescriptor, SamplerBindingType, ShaderStages,
        StorageTextureAccess, TextureFormat, TextureFormatFeatureFlags, TextureSampleType,
    },
    renderer::{RenderAdapter, RenderContext, RenderDevice, ViewQuery},
    uniform::DynamicUniformIndex,
    view::{ViewTarget, ViewUniform, ViewUniformOffset, ViewUniforms},
};
use bevy_shader::{Shader, ShaderDefVal};
use bevy_platform::collections::HashMap;
use bevy_utils::default;

/// Resource holding the Solari lighting pipeline configuration.
///
/// Pipelines are queued per [`SolariExperiment`] variant on first use, see
/// [`prepare_solari_lighting_pipelines`].
#[derive(Resource)]
pub struct SolariLightingPipelines {
    scene_bind_group_layout: BindGroupLayoutDescriptor,
    bind_group_layout: BindGroupLayoutDescriptor,
    bind_group_layout_restir: BindGroupLayoutDescriptor,
    bind_group_layout_world_cache_active_cells_dispatch: BindGroupLayoutDescriptor,
    #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
    bind_group_layout_resolve_dlss_rr_textures: BindGroupLayoutDescriptor,
    motion_vectors_storage_read_write: bool,
    shaders: SolariLightingShaders,
    sets: HashMap<SolariExperiment, PipelineSet>,
}

struct SolariLightingShaders {
    world_cache_compact: Handle<Shader>,
    world_cache_update: Handle<Shader>,
    presample_light_tiles: Handle<Shader>,
    restir: Handle<Shader>,
    no_restir: Handle<Shader>,
    #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
    resolve_dlss_rr_textures: Handle<Shader>,
}

struct PipelineSet {
    decay_world_cache_pipeline: CachedComputePipelineId,
    compact_world_cache_single_block_pipeline: CachedComputePipelineId,
    compact_world_cache_blocks_pipeline: CachedComputePipelineId,
    compact_world_cache_write_active_cells_pipeline: CachedComputePipelineId,
    update_world_cache_pipeline: StagePipelineId,
    update_world_cache_force_opaque_pipeline: StagePipelineId,
    presample_light_tiles_pipeline: CachedComputePipelineId,
    restir: RestirPipelines,
    no_restir: NoRestirPipelines,
    #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
    resolve_dlss_rr_textures_pipeline: CachedComputePipelineId,
}

struct RestirPipelines {
    initial: StagePipelineId,
    #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
    initial_with_psr: StagePipelineId,
    temporal: StagePipelineId,
    spatial_and_shade: StagePipelineId,
}

struct NoRestirPipelines {
    initial_and_shade: StagePipelineId,
    #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
    initial_and_shade_with_psr: StagePipelineId,
}

/// A pass that an experiment variant runs either as a compute or as a ray tracing pipeline.
#[derive(Clone, Copy)]
enum StagePipelineId {
    Compute(CachedComputePipelineId),
    RayTracing(CachedRayTracingPipelineId),
}

#[derive(Clone, Copy)]
enum StagePipeline<'a> {
    Compute(&'a ComputePipeline),
    RayTracing(&'a RayTracingPipeline),
}

impl StagePipelineId {
    fn get(self, pipeline_cache: &PipelineCache) -> Option<StagePipeline<'_>> {
        match self {
            Self::Compute(id) => pipeline_cache
                .get_compute_pipeline(id)
                .map(StagePipeline::Compute),
            Self::RayTracing(id) => pipeline_cache
                .get_ray_tracing_pipeline(id)
                .map(StagePipeline::RayTracing),
        }
    }
}

#[cfg(any(not(feature = "dlss"), feature = "force_disable_dlss"))]
type SolariLightingViewQuery = (
    &'static SolariLighting,
    &'static SolariLightingResources,
    &'static ViewTarget,
    &'static ViewPrepassTextures,
    &'static ViewUniformOffset,
    &'static PreviousViewUniformOffset,
    Option<&'static AtmosphereTextures>,
    Option<&'static DynamicUniformIndex<GpuAtmosphere>>,
);

#[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
type SolariLightingViewQuery = (
    &'static SolariLighting,
    &'static SolariLightingResources,
    &'static ViewTarget,
    &'static ViewPrepassTextures,
    &'static ViewUniformOffset,
    &'static PreviousViewUniformOffset,
    Option<&'static AtmosphereTextures>,
    Option<&'static DynamicUniformIndex<GpuAtmosphere>>,
    Option<&'static ViewDlssRayReconstructionTextures>,
);

pub fn solari_lighting(
    view: ViewQuery<SolariLightingViewQuery>,
    solari_pipelines: Option<Res<SolariLightingPipelines>>,
    experiment: Res<SolariExperiment>,
    pipeline_cache: Res<PipelineCache>,
    scene_bindings: Res<RaytracingSceneBindings>,
    view_uniforms: Res<ViewUniforms>,
    previous_view_uniforms: Res<PreviousViewUniforms>,
    atmosphere_bindings: AtmosphereBindings,
    render_device: Res<RenderDevice>,
    mut ctx: RenderContext,
) {
    #[cfg(any(not(feature = "dlss"), feature = "force_disable_dlss"))]
    let (
        solari_lighting,
        solari_lighting_resources,
        view_target,
        view_prepass_textures,
        view_uniform_offset,
        previous_view_uniform_offset,
        atmosphere_textures,
        atmosphere_uniform_index,
    ) = view.into_inner();

    #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
    let (
        solari_lighting,
        solari_lighting_resources,
        view_target,
        view_prepass_textures,
        view_uniform_offset,
        previous_view_uniform_offset,
        atmosphere_textures,
        atmosphere_uniform_index,
        view_dlss_rr_textures,
    ) = view.into_inner();

    let Some(pipelines) = solari_pipelines else {
        return;
    };
    // Queued by prepare_solari_lighting_pipelines
    let Some(set) = pipelines.sets.get(&*experiment) else {
        return;
    };

    let update_world_cache_pipeline_id =
        if solari_lighting.world_cache_force_opaque && !experiment.world_cache_alpha_test {
            set.update_world_cache_force_opaque_pipeline
        } else {
            set.update_world_cache_pipeline
        };

    let restir = solari_lighting_resources.reservoirs.as_ref().zip(
        view_prepass_textures
            .previous_deferred_view()
            .zip(view_prepass_textures.previous_depth_only_view()),
    );

    #[cfg(any(not(feature = "dlss"), feature = "force_disable_dlss"))]
    let (initial_pipeline_id, reuse_pipeline_ids) = if restir.is_some() {
        (
            set.restir.initial,
            Some((
                set.restir.temporal,
                set.restir.spatial_and_shade,
            )),
        )
    } else {
        (set.no_restir.initial_and_shade, None)
    };

    #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
    let (initial_pipeline_id, reuse_pipeline_ids) =
        match (restir.is_some(), view_dlss_rr_textures.is_some()) {
            (true, true) => (
                set.restir.initial_with_psr,
                Some((
                    set.restir.temporal,
                    set.restir.spatial_and_shade,
                )),
            ),
            (true, false) => (
                set.restir.initial,
                Some((
                    set.restir.temporal,
                    set.restir.spatial_and_shade,
                )),
            ),
            (false, true) => (set.no_restir.initial_and_shade_with_psr, None),
            (false, false) => (set.no_restir.initial_and_shade, None),
        };

    let (
        Some(decay_world_cache_pipeline),
        Some(compact_world_cache_single_block_pipeline),
        Some(compact_world_cache_blocks_pipeline),
        Some(compact_world_cache_write_active_cells_pipeline),
        Some(update_world_cache_pipeline),
        Some(presample_light_tiles_pipeline),
        Some(initial_pipeline),
        Some(scene_bind_group),
        Some(gbuffer),
        Some(depth_buffer),
        Some(motion_vectors),
        Some(view_uniforms_binding),
        Some(previous_view_uniforms_binding),
    ) = (
        pipeline_cache.get_compute_pipeline(set.decay_world_cache_pipeline),
        pipeline_cache.get_compute_pipeline(set.compact_world_cache_single_block_pipeline),
        pipeline_cache.get_compute_pipeline(set.compact_world_cache_blocks_pipeline),
        pipeline_cache
            .get_compute_pipeline(set.compact_world_cache_write_active_cells_pipeline),
        update_world_cache_pipeline_id.get(&pipeline_cache),
        pipeline_cache.get_compute_pipeline(set.presample_light_tiles_pipeline),
        initial_pipeline_id.get(&pipeline_cache),
        &scene_bindings.bind_group,
        view_prepass_textures.deferred_view(),
        view_prepass_textures.depth_only_view(),
        view_prepass_textures.motion_vectors_view(),
        view_uniforms.uniforms.binding(),
        previous_view_uniforms.uniforms.binding(),
    )
    else {
        return;
    };

    let atmosphere = atmosphere_bindings.view(atmosphere_textures, atmosphere_uniform_index);

    let reuse_pipelines = match reuse_pipeline_ids {
        Some((temporal_id, spatial_and_shade_id)) => match (
            temporal_id.get(&pipeline_cache),
            spatial_and_shade_id.get(&pipeline_cache),
        ) {
            (Some(temporal), Some(spatial_and_shade)) => Some((temporal, spatial_and_shade)),
            _ => return,
        },
        None => None,
    };

    #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
    let Some(resolve_dlss_rr_textures_pipeline) =
        pipeline_cache.get_compute_pipeline(set.resolve_dlss_rr_textures_pipeline)
    else {
        return;
    };

    // Past every bail-out, so this view's reservoirs will be brought up to this frame's light ids
    if restir.is_some() {
        scene_bindings.note_light_translations_consumed();
    }

    let view_target_attachment = view_target.get_unsampled_color_attachment();

    let s = solari_lighting_resources;
    let bind_group = render_device.create_bind_group(
        "solari_lighting_bind_group",
        &pipeline_cache.get_bind_group_layout(&pipelines.bind_group_layout),
        &BindGroupEntries::sequential((
            view_target_attachment.view,
            s.light_tile_samples.as_entire_binding(),
            s.light_tile_resolved_samples.as_entire_binding(),
            gbuffer,
            depth_buffer,
            motion_vectors,
            view_uniforms_binding.clone(),
            previous_view_uniforms_binding.clone(),
            s.world_cache.as_entire_binding(),
            s.constants.as_entire_binding(),
            atmosphere.transmittance_lut,
            atmosphere.sampler,
            atmosphere.uniform.clone(),
        )),
    );

    let bind_group_restir =
        restir.map(|(reservoirs, (previous_gbuffer, previous_depth_buffer))| {
            render_device.create_bind_group(
                "solari_lighting_bind_group_restir",
                &pipeline_cache.get_bind_group_layout(&pipelines.bind_group_layout_restir),
                &BindGroupEntries::sequential((
                    view_target_attachment.view,
                    s.light_tile_samples.as_entire_binding(),
                    s.light_tile_resolved_samples.as_entire_binding(),
                    gbuffer,
                    depth_buffer,
                    motion_vectors,
                    view_uniforms_binding,
                    previous_view_uniforms_binding,
                    s.world_cache.as_entire_binding(),
                    s.constants.as_entire_binding(),
                    atmosphere.transmittance_lut,
                    atmosphere.sampler,
                    atmosphere.uniform,
                    previous_gbuffer,
                    previous_depth_buffer,
                    reservoirs.a.as_entire_binding(),
                    reservoirs.b.as_entire_binding(),
                )),
            )
        });

    let bind_group_world_cache_active_cells_dispatch = render_device.create_bind_group(
        "solari_lighting_bind_group_world_cache_active_cells_dispatch",
        &pipeline_cache
            .get_bind_group_layout(&pipelines.bind_group_layout_world_cache_active_cells_dispatch),
        &BindGroupEntries::single(s.world_cache_active_cells_dispatch.as_entire_binding()),
    );

    #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
    let bind_group_resolve_dlss_rr_textures = view_dlss_rr_textures.map(|d| {
        render_device.create_bind_group(
            "solari_lighting_bind_group_resolve_dlss_rr_textures",
            &pipeline_cache
                .get_bind_group_layout(&pipelines.bind_group_layout_resolve_dlss_rr_textures),
            &BindGroupEntries::sequential((
                &d.diffuse_albedo.default_view,
                &d.specular_albedo.default_view,
                &d.normal_roughness.default_view,
                &d.depth.default_view,
                &d.specular_motion_vectors.default_view,
            )),
        )
    });

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();

    let command_encoder = ctx.command_encoder();

    // Clear the view target if we're the first node to write to it
    if matches!(view_target_attachment.ops.load, LoadOp::Clear(_)) {
        command_encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("solari_lighting_clear"),
            color_attachments: &[Some(view_target_attachment)],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
    }

    let mut pass = command_encoder.begin_compute_pass(&ComputePassDescriptor {
        label: Some("solari_lighting"),
        timestamp_writes: None,
    });

    let dx = solari_lighting_resources.view_size.x.div_ceil(8);
    let dy = solari_lighting_resources.view_size.y.div_ceil(8);
    let (view_width, view_height) = (
        solari_lighting_resources.view_size.x,
        solari_lighting_resources.view_size.y,
    );

    pass.set_bind_group(0, scene_bind_group, &[]);
    pass.set_bind_group(
        1,
        &bind_group,
        &[
            view_uniform_offset.offset,
            previous_view_uniform_offset.offset,
            atmosphere.offset,
        ],
    );

    #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
    if let Some(bind_group_resolve_dlss_rr_textures) = &bind_group_resolve_dlss_rr_textures {
        pass.set_bind_group(2, bind_group_resolve_dlss_rr_textures, &[]);
        pass.set_pipeline(resolve_dlss_rr_textures_pipeline);
        pass.dispatch_workgroups(dx, dy, 1);
    }

    let d = diagnostics.time_span(&mut pass, "solari_lighting/presample_light_tiles");
    pass.set_pipeline(presample_light_tiles_pipeline);
    pass.dispatch_workgroups(LIGHT_TILE_BLOCKS as u32, 1, 1);
    d.end(&mut pass);

    drop(pass);

    // The world cache span covers the compaction compute pass and the update ray tracing pass
    let world_cache_span = diagnostics.time_span(command_encoder, "solari_lighting/world_cache");

    let mut pass = command_encoder.begin_compute_pass(&ComputePassDescriptor {
        label: Some("solari_lighting_world_cache_compact"),
        timestamp_writes: None,
    });
    pass.set_bind_group(0, scene_bind_group, &[]);
    pass.set_bind_group(
        1,
        &bind_group,
        &[
            view_uniform_offset.offset,
            previous_view_uniform_offset.offset,
            atmosphere.offset,
        ],
    );
    pass.set_bind_group(2, &bind_group_world_cache_active_cells_dispatch, &[]);

    pass.set_pipeline(decay_world_cache_pipeline);
    pass.dispatch_workgroups((WORLD_CACHE_SIZE / 1024) as u32, 1, 1);

    pass.set_pipeline(compact_world_cache_single_block_pipeline);
    pass.dispatch_workgroups((WORLD_CACHE_SIZE / 1024) as u32, 1, 1);

    pass.set_pipeline(compact_world_cache_blocks_pipeline);
    pass.dispatch_workgroups(1, 1, 1);

    pass.set_pipeline(compact_world_cache_write_active_cells_pipeline);
    pass.dispatch_workgroups((WORLD_CACHE_SIZE / 1024) as u32, 1, 1);

    drop(pass);

    let view_offsets = [
        view_uniform_offset.offset,
        previous_view_uniform_offset.offset,
        atmosphere.offset,
    ];
    match update_world_cache_pipeline {
        StagePipeline::Compute(update_world_cache_pipeline) => {
            let mut pass = command_encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("solari_lighting_world_cache_update"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, scene_bind_group, &[]);
            pass.set_bind_group(1, &bind_group, &view_offsets);
            pass.set_pipeline(update_world_cache_pipeline);
            // The compaction pass writes the workgroup count as (ceil(update_count / 64), 1, 1)
            pass.dispatch_workgroups_indirect(
                &solari_lighting_resources.world_cache_active_cells_dispatch,
                0,
            );
        }
        StagePipeline::RayTracing(update_world_cache_pipeline) => {
            let mut pass = command_encoder.begin_ray_tracing_pass(&RayTracingPassDescriptor {
                label: Some("solari_lighting_world_cache_update"),
            });
            pass.set_bind_group(0, scene_bind_group, &[]);
            pass.set_bind_group(1, &bind_group, &view_offsets);
            pass.set_pipeline(update_world_cache_pipeline);
            // The compaction pass writes the ray count as (64, ceil(update_count / 64), 1)
            pass.trace_rays_indirect(
                &solari_lighting_resources.world_cache_active_cells_dispatch,
                0,
            );
        }
    }

    world_cache_span.end(command_encoder);

    if experiment.terminate_stats {
        command_encoder.clear_buffer(
            &s.world_cache,
            WORLD_CACHE_TERMINATE_STATS_OFFSET,
            Some(8 * size_of::<u32>() as u64),
        );
    }
    let lighting_span = diagnostics.time_span(command_encoder, "solari_lighting/lighting");

    // Per-pixel ray generation launch: 8x8 tiles of 64 consecutive launch ids with TILE_SWIZZLE
    let (launch_x, launch_y) = if experiment.tile_swizzle {
        (64, dx * dy)
    } else {
        (view_width, view_height)
    };
    let bind_group_1 = bind_group_restir.as_ref().unwrap_or(&bind_group);

    // compute_lighting: no_restir.wesl's compute initial_and_shade uses 8x4 workgroups
    if let StagePipeline::Compute(initial_pipeline) = initial_pipeline {
        let mut pass = command_encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("solari_lighting_lighting"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, scene_bind_group, &[]);
        pass.set_bind_group(1, bind_group_1, &view_offsets);
        #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
        if let Some(bind_group_resolve_dlss_rr_textures) = &bind_group_resolve_dlss_rr_textures {
            pass.set_bind_group(2, bind_group_resolve_dlss_rr_textures, &[]);
        }
        pass.set_pipeline(initial_pipeline);
        pass.dispatch_workgroups(dx, view_height.div_ceil(4), 1);
    }

    let mut pass = command_encoder.begin_ray_tracing_pass(&RayTracingPassDescriptor {
        label: Some("solari_lighting_lighting"),
    });
    pass.set_bind_group(0, scene_bind_group, &[]);
    pass.set_bind_group(1, bind_group_1, &view_offsets);
    #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
    if let Some(bind_group_resolve_dlss_rr_textures) = &bind_group_resolve_dlss_rr_textures {
        pass.set_bind_group(2, bind_group_resolve_dlss_rr_textures, &[]);
    }
    if let StagePipeline::RayTracing(initial_pipeline) = initial_pipeline {
        pass.set_pipeline(initial_pipeline);
        pass.trace_rays(launch_x, launch_y, 1);
    }

    let mut compute_reuse = Vec::new();
    if let Some((temporal_pipeline, spatial_and_shade_pipeline)) = reuse_pipelines {
        for pipeline in [temporal_pipeline, spatial_and_shade_pipeline] {
            match pipeline {
                StagePipeline::RayTracing(pipeline) => {
                    pass.set_pipeline(pipeline);
                    pass.trace_rays(launch_x, launch_y, 1);
                }
                StagePipeline::Compute(pipeline) => compute_reuse.push(pipeline),
            }
        }
    }
    drop(pass);

    if !compute_reuse.is_empty() {
        let mut pass = command_encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("solari_lighting_reuse"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, scene_bind_group, &[]);
        pass.set_bind_group(1, bind_group_1, &view_offsets);
        for pipeline in compute_reuse {
            pass.set_pipeline(pipeline);
            pass.dispatch_workgroups(dx, dy, 1);
        }
    }

    lighting_span.end(command_encoder);

    // Active cell count readback.
    diagnostics.record_u32(
        ctx.command_encoder(),
        &s.world_cache.slice(
            WORLD_CACHE_ACTIVE_CELLS_COUNT_OFFSET
                ..WORLD_CACHE_ACTIVE_CELLS_COUNT_OFFSET + size_of::<u32>() as u64,
        ),
        "solari_lighting/world_cache_active_cells_count",
    );
    if experiment.terminate_stats {
        const NAMES: [&str; 8] = [
            "solari_lighting/terminate_stats_0",
            "solari_lighting/terminate_stats_1",
            "solari_lighting/terminate_stats_2",
            "solari_lighting/terminate_stats_3",
            "solari_lighting/terminate_stats_4",
            "solari_lighting/terminate_stats_5",
            "solari_lighting/terminate_stats_6",
            "solari_lighting/terminate_stats_7",
        ];
        for (i, name) in NAMES.into_iter().enumerate() {
            let offset = WORLD_CACHE_TERMINATE_STATS_OFFSET + (i * size_of::<u32>()) as u64;
            diagnostics.record_u32(
                ctx.command_encoder(),
                &s.world_cache.slice(offset..offset + size_of::<u32>() as u64),
                name,
            );
        }
    }
}

/// Initializes the Solari lighting pipelines at render startup.
pub fn init_solari_lighting_pipelines(
    mut commands: Commands,
    scene_bindings: Res<RaytracingSceneBindings>,
    asset_server: Res<AssetServer>,
    render_adapter: Res<RenderAdapter>,
) {
    let motion_vectors_storage_read_write = render_adapter
        .get_texture_format_features(MOTION_VECTOR_PREPASS_FORMAT)
        .flags
        .contains(TextureFormatFeatureFlags::STORAGE_READ_WRITE);
    let motion_vectors_binding = if motion_vectors_storage_read_write {
        texture_storage_2d(TextureFormat::Rg16Float, StorageTextureAccess::ReadWrite)
    } else {
        texture_2d(TextureSampleType::Float { filterable: false })
    };

    let bind_group_layout = BindGroupLayoutDescriptor::new(
        "solari_lighting_bind_group_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE | ShaderStages::RAY_GENERATION,
            (
                texture_storage_2d(TextureFormat::Rgba16Float, StorageTextureAccess::ReadWrite),
                storage_buffer_sized(false, None),
                storage_buffer_sized(false, None),
                texture_2d(TextureSampleType::Uint),
                texture_depth_2d(),
                motion_vectors_binding,
                uniform_buffer::<ViewUniform>(true),
                uniform_buffer::<PreviousViewData>(true),
                storage_buffer_sized(false, None),
                uniform_buffer_sized(false, None),
                texture_2d(TextureSampleType::Float { filterable: true }),
                sampler(SamplerBindingType::Filtering),
                uniform_buffer::<GpuAtmosphere>(true),
            ),
        ),
    );

    let bind_group_layout_restir = BindGroupLayoutDescriptor::new(
        "solari_lighting_bind_group_layout_restir",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE | ShaderStages::RAY_GENERATION,
            (
                texture_storage_2d(TextureFormat::Rgba16Float, StorageTextureAccess::ReadWrite),
                storage_buffer_sized(false, None),
                storage_buffer_sized(false, None),
                texture_2d(TextureSampleType::Uint),
                texture_depth_2d(),
                motion_vectors_binding,
                uniform_buffer::<ViewUniform>(true),
                uniform_buffer::<PreviousViewData>(true),
                storage_buffer_sized(false, None),
                uniform_buffer_sized(false, None),
                texture_2d(TextureSampleType::Float { filterable: true }),
                sampler(SamplerBindingType::Filtering),
                uniform_buffer::<GpuAtmosphere>(true),
                texture_2d(TextureSampleType::Uint),
                texture_depth_2d(),
                storage_buffer_sized(false, None),
                storage_buffer_sized(false, None),
            ),
        ),
    );

    let bind_group_layout_world_cache_active_cells_dispatch = BindGroupLayoutDescriptor::new(
        "solari_lighting_bind_group_layout_world_cache_active_cells_dispatch",
        &BindGroupLayoutEntries::single(
            ShaderStages::COMPUTE | ShaderStages::RAY_GENERATION,
            storage_buffer_sized(false, None),
        ),
    );

    #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
    let bind_group_layout_resolve_dlss_rr_textures = BindGroupLayoutDescriptor::new(
        "solari_lighting_bind_group_layout_resolve_dlss_rr_textures",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE | ShaderStages::RAY_GENERATION,
            (
                texture_storage_2d(TextureFormat::Rgba8Unorm, StorageTextureAccess::WriteOnly),
                texture_storage_2d(TextureFormat::Rgba8Unorm, StorageTextureAccess::WriteOnly),
                texture_storage_2d(TextureFormat::Rgba16Float, StorageTextureAccess::WriteOnly),
                texture_storage_2d(TextureFormat::R32Float, StorageTextureAccess::WriteOnly),
                texture_storage_2d(TextureFormat::Rg16Float, StorageTextureAccess::WriteOnly),
            ),
        ),
    );

    commands.insert_resource(SolariLightingPipelines {
        scene_bind_group_layout: scene_bindings.bind_group_layout.clone(),
        bind_group_layout,
        bind_group_layout_restir,
        bind_group_layout_world_cache_active_cells_dispatch,
        #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
        bind_group_layout_resolve_dlss_rr_textures,
        motion_vectors_storage_read_write,
        shaders: SolariLightingShaders {
            world_cache_compact: load_embedded_asset!(
                asset_server.as_ref(),
                "world_cache_compact.wesl"
            ),
            world_cache_update: load_embedded_asset!(
                asset_server.as_ref(),
                "world_cache_update.wesl"
            ),
            presample_light_tiles: load_embedded_asset!(
                asset_server.as_ref(),
                "presample_light_tiles.wesl"
            ),
            restir: load_embedded_asset!(asset_server.as_ref(), "restir.wesl"),
            no_restir: load_embedded_asset!(asset_server.as_ref(), "no_restir.wesl"),
            #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
            resolve_dlss_rr_textures: load_embedded_asset!(
                asset_server.as_ref(),
                "resolve_dlss_rr_textures.wesl"
            ),
        },
        sets: HashMap::default(),
    });
}

/// Queues the pipelines of the current [`SolariExperiment`] variant the first time it is used.
pub fn prepare_solari_lighting_pipelines(
    pipelines: Option<ResMut<SolariLightingPipelines>>,
    experiment: Res<SolariExperiment>,
    pipeline_cache: Res<PipelineCache>,
) {
    let Some(mut pipelines) = pipelines else {
        return;
    };
    if !pipelines.sets.contains_key(&*experiment) {
        let set = pipelines.queue_pipeline_set(&experiment, &pipeline_cache);
        pipelines.sets.insert(experiment.clone(), set);
    }
}

/// How a pass runs in an experiment variant.
#[derive(Clone, Copy, PartialEq)]
enum Stage {
    Compute,
    RayTracing,
}

impl SolariLightingPipelines {
    fn queue_pipeline_set(
        &self,
        experiment: &SolariExperiment,
        pipeline_cache: &PipelineCache,
    ) -> PipelineSet {
        let layout_and_shader_defs = |restir: bool,
                                      extra_bind_group: ExtraBindGroup,
                                      extra_shader_defs: Vec<ShaderDefVal>,
                                      stage: Stage| {
            let group_1 = if restir {
                &self.bind_group_layout_restir
            } else {
                &self.bind_group_layout
            };
            let mut layout = vec![self.scene_bind_group_layout.clone(), group_1.clone()];
            match extra_bind_group {
                ExtraBindGroup::None => {}
                ExtraBindGroup::WorldCacheDispatch => {
                    layout.push(self.bind_group_layout_world_cache_active_cells_dispatch.clone());
                }
                #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
                ExtraBindGroup::DlssRrGuideBuffers => {
                    layout.push(self.bind_group_layout_resolve_dlss_rr_textures.clone());
                }
            }

            let mut shader_defs = vec![ShaderDefVal::UInt(
                "WORLD_CACHE_SIZE".into(),
                WORLD_CACHE_SIZE as u32,
            )];
            if self.motion_vectors_storage_read_write {
                shader_defs.push("MOTION_VECTORS_READ_WRITE".into());
            }
            if restir {
                shader_defs.push("RESTIR".into());
            }
            match extra_bind_group {
                ExtraBindGroup::None => {}
                ExtraBindGroup::WorldCacheDispatch => {
                    shader_defs.push("WORLD_CACHE_NON_ATOMIC_LIFE_BUFFER".into());
                }
                #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
                ExtraBindGroup::DlssRrGuideBuffers => {
                    shader_defs.push("DLSS_RR_GUIDE_BUFFERS".into());
                }
            }
            shader_defs.extend_from_slice(&extra_shader_defs);
            let mut experiment_defs = experiment.shader_defs(stage == Stage::Compute);
            // pack's state packing is non-ReSTIR only: with ReSTIR it stores x1_brdf and the
            // throughput divided by it as f16, which overflow on glossy floors (Zero-Day blows out
            // on the 5080 once reorderThread forces the round trip). ReSTIR keeps lean.
            if restir {
                experiment_defs.retain(
                    |def| !matches!(def, ShaderDefVal::Bool(name, _) if name == "PACK_LIVE_STATE" || name == "PACK_MORE"),
                );
            }
            shader_defs.extend(experiment_defs);
            if experiment.compute_world_cache {
                shader_defs.push("WORLD_CACHE_UPDATE_COMPUTE".into());
            }

            (layout, shader_defs)
        };

        let create_pipeline = |label: &'static str,
                               entry_point: &'static str,
                               shader: &Handle<Shader>,
                               restir: bool,
                               extra_bind_group: ExtraBindGroup,
                               extra_shader_defs: Vec<ShaderDefVal>| {
            let (layout, shader_defs) =
                layout_and_shader_defs(restir, extra_bind_group, extra_shader_defs, Stage::Compute);
            pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
                label: Some(label.into()),
                layout,
                shader: shader.clone(),
                shader_defs,
                entry_point: Some(entry_point.into()),
                ..default()
            })
        };

        let create_ray_tracing_pipeline = |label: &'static str,
                                           entry_point: &'static str,
                                           shader: &Handle<Shader>,
                                           restir: bool,
                                           extra_bind_group: ExtraBindGroup,
                                           extra_shader_defs: Vec<ShaderDefVal>| {
            let (layout, shader_defs) = layout_and_shader_defs(
                restir,
                extra_bind_group,
                extra_shader_defs,
                Stage::RayTracing,
            );
            pipeline_cache.queue_ray_tracing_pipeline(RayTracingPipelineDescriptor {
                label: Some(label.into()),
                layout,
                shader: shader.clone(),
                shader_defs,
                ray_generation_entry_point: entry_point.into(),
                miss_entry_point: "miss".into(),
                hit_groups: experiment.hit_groups(),
                // Hit objects are traced and executed from ray generation only
                max_recursion_depth: 1,
                ..default()
            })
        };

        let create_stage_pipeline = |stage: Stage,
                                     label: &'static str,
                                     entry_point: &'static str,
                                     shader: &Handle<Shader>,
                                     restir: bool,
                                     extra_bind_group: ExtraBindGroup,
                                     extra_shader_defs: Vec<ShaderDefVal>| {
            match stage {
                Stage::Compute => StagePipelineId::Compute(create_pipeline(
                    label,
                    entry_point,
                    shader,
                    restir,
                    extra_bind_group,
                    extra_shader_defs,
                )),
                Stage::RayTracing => StagePipelineId::RayTracing(create_ray_tracing_pipeline(
                    label,
                    entry_point,
                    shader,
                    restir,
                    extra_bind_group,
                    extra_shader_defs,
                )),
            }
        };

        let world_cache_stage = if experiment.compute_world_cache {
            Stage::Compute
        } else {
            Stage::RayTracing
        };
        let reuse_stage = if experiment.compute_reuse {
            Stage::Compute
        } else {
            Stage::RayTracing
        };
        let lighting_stage = if experiment.compute_lighting {
            Stage::Compute
        } else {
            Stage::RayTracing
        };
        let shaders = &self.shaders;

        PipelineSet {
            decay_world_cache_pipeline: create_pipeline(
                "solari_lighting_decay_world_cache_pipeline",
                "decay_world_cache",
                &shaders.world_cache_compact,
                false,
                ExtraBindGroup::WorldCacheDispatch,
                vec![],
            ),
            compact_world_cache_single_block_pipeline: create_pipeline(
                "solari_lighting_compact_world_cache_single_block_pipeline",
                "compact_world_cache_single_block",
                &shaders.world_cache_compact,
                false,
                ExtraBindGroup::WorldCacheDispatch,
                vec![],
            ),
            compact_world_cache_blocks_pipeline: create_pipeline(
                "solari_lighting_compact_world_cache_blocks_pipeline",
                "compact_world_cache_blocks",
                &shaders.world_cache_compact,
                false,
                ExtraBindGroup::WorldCacheDispatch,
                vec![],
            ),
            compact_world_cache_write_active_cells_pipeline: create_pipeline(
                "solari_lighting_compact_world_cache_write_active_cells_pipeline",
                "compact_world_cache_write_active_cells",
                &shaders.world_cache_compact,
                false,
                ExtraBindGroup::WorldCacheDispatch,
                vec![],
            ),
            update_world_cache_pipeline: create_stage_pipeline(
                world_cache_stage,
                "solari_lighting_update_world_cache_pipeline",
                "update_world_cache",
                &shaders.world_cache_update,
                false,
                ExtraBindGroup::None,
                vec!["WORLD_CACHE_QUERY_ATOMIC_MAX_LIFETIME".into()],
            ),
            update_world_cache_force_opaque_pipeline: create_stage_pipeline(
                world_cache_stage,
                "solari_lighting_update_world_cache_force_opaque_pipeline",
                "update_world_cache",
                &shaders.world_cache_update,
                false,
                ExtraBindGroup::None,
                vec![
                    "WORLD_CACHE_QUERY_ATOMIC_MAX_LIFETIME".into(),
                    "WORLD_CACHE_FORCE_OPAQUE".into(),
                ],
            ),
            presample_light_tiles_pipeline: create_pipeline(
                "solari_lighting_presample_light_tiles_pipeline",
                "presample_light_tiles",
                &shaders.presample_light_tiles,
                false,
                ExtraBindGroup::None,
                vec![],
            ),
            restir: RestirPipelines {
                initial: StagePipelineId::RayTracing(create_ray_tracing_pipeline(
                    "solari_lighting_restir_initial_pipeline",
                    "initial",
                    &shaders.restir,
                    true,
                    ExtraBindGroup::None,
                    vec![],
                )),
                #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
                initial_with_psr: StagePipelineId::RayTracing(create_ray_tracing_pipeline(
                    "solari_lighting_restir_initial_with_psr_pipeline",
                    "initial",
                    &shaders.restir,
                    true,
                    ExtraBindGroup::DlssRrGuideBuffers,
                    vec![],
                )),
                temporal: create_stage_pipeline(
                    reuse_stage,
                    "solari_lighting_restir_temporal_pipeline",
                    "temporal",
                    &shaders.restir,
                    true,
                    ExtraBindGroup::None,
                    vec![],
                ),
                spatial_and_shade: create_stage_pipeline(
                    reuse_stage,
                    "solari_lighting_restir_spatial_and_shade_pipeline",
                    "spatial_and_shade",
                    &shaders.restir,
                    true,
                    ExtraBindGroup::None,
                    vec!["SPATIAL_MERGE".into()],
                ),
            },
            no_restir: NoRestirPipelines {
                initial_and_shade: create_stage_pipeline(
                    lighting_stage,
                    "solari_lighting_initial_and_shade_pipeline",
                    "initial_and_shade",
                    &shaders.no_restir,
                    false,
                    ExtraBindGroup::None,
                    vec![],
                ),
                #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
                initial_and_shade_with_psr: create_stage_pipeline(
                    lighting_stage,
                    "solari_lighting_initial_and_shade_with_psr_pipeline",
                    "initial_and_shade",
                    &shaders.no_restir,
                    false,
                    ExtraBindGroup::DlssRrGuideBuffers,
                    vec![],
                ),
            },
            #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
            resolve_dlss_rr_textures_pipeline: create_pipeline(
                "solari_lighting_resolve_dlss_rr_textures_pipeline",
                "resolve_dlss_rr_textures",
                &shaders.resolve_dlss_rr_textures,
                false,
                ExtraBindGroup::DlssRrGuideBuffers,
                vec![],
            ),
        }
    }
}

#[derive(Clone, Copy)]
enum ExtraBindGroup {
    None,
    WorldCacheDispatch,
    #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
    DlssRrGuideBuffers,
}
