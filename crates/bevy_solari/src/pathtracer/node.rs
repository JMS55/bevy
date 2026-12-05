use super::{prepare::PathtracerAccumulationTexture, Pathtracer};
use crate::experiment::SolariExperiment;
use crate::scene::{AtmosphereBindings, RaytracingSceneBindings};
use bevy_asset::{load_embedded_asset, AssetServer, Handle};
use bevy_ecs::{prelude::*, resource::Resource, system::Commands};
use bevy_pbr::resources::{AtmosphereTextures, GpuAtmosphere};
use bevy_render::{
    camera::ExtractedCamera,
    render_resource::{
        binding_types::{sampler, texture_2d, texture_storage_2d, uniform_buffer},
        BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries,
        CachedRayTracingPipelineId, ImageSubresourceRange, PipelineCache, RayTracingPassDescriptor,
        RayTracingPipelineDescriptor, SamplerBindingType, ShaderStages,
        StorageTextureAccess, TextureFormat, TextureSampleType,
    },
    renderer::{RenderContext, RenderDevice, ViewQuery},
    uniform::DynamicUniformIndex,
    view::{ViewTarget, ViewUniform, ViewUniformOffset, ViewUniforms},
};
use bevy_platform::collections::HashMap;
use bevy_shader::{Shader, ShaderDefVal};
use bevy_utils::default;

/// Resource holding the pathtracer pipeline configuration.
#[derive(Resource)]
pub struct PathtracerPipelines {
    scene_bind_group_layout: BindGroupLayoutDescriptor,
    bind_group_layout: BindGroupLayoutDescriptor,
    shader: Handle<Shader>,
    /// Queued per [`SolariExperiment`] variant on first use.
    pipelines: HashMap<SolariExperiment, CachedRayTracingPipelineId>,
}

/// Queues the pathtracer pipeline of the current [`SolariExperiment`] variant the first time it
/// is used.
pub fn prepare_pathtracer_pipelines(
    pipelines: Option<ResMut<PathtracerPipelines>>,
    experiment: Res<SolariExperiment>,
    pipeline_cache: Res<PipelineCache>,
) {
    let Some(mut pipelines) = pipelines else {
        return;
    };
    if pipelines.pipelines.contains_key(&*experiment) {
        return;
    }
    let pipeline = pipeline_cache.queue_ray_tracing_pipeline(RayTracingPipelineDescriptor {
        label: Some("pathtracer_pipeline".into()),
        layout: vec![
            pipelines.scene_bind_group_layout.clone(),
            pipelines.bind_group_layout.clone(),
        ],
        shader: pipelines.shader.clone(),
        // REORDER_TERMINATE_EXACT and TERMINATE_STATS read the realtime world cache bindings
        shader_defs: experiment
            .shader_defs(false)
            .into_iter()
            .filter(|def| {
                !matches!(def, ShaderDefVal::Bool(name, _) if name == "REORDER_TERMINATE_EXACT" || name == "TERMINATE_STATS")
            })
            .collect(),
        ray_generation_entry_point: "pathtrace".into(),
        miss_entry_point: "miss".into(),
        hit_groups: experiment.hit_groups(),
        // Hit objects are traced and executed from ray generation only
        max_recursion_depth: 1,
        ..default()
    });
    pipelines.pipelines.insert(experiment.clone(), pipeline);
}

/// Initializes the pathtracer pipelines at render startup.
pub fn init_pathtracer_pipelines(
    mut commands: Commands,
    scene_bindings: Res<RaytracingSceneBindings>,
    asset_server: Res<AssetServer>,
) {
    let bind_group_layout = BindGroupLayoutDescriptor::new(
        "pathtracer_bind_group_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::RAY_GENERATION,
            (
                (
                    0,
                    texture_storage_2d(TextureFormat::Rgba32Float, StorageTextureAccess::ReadWrite),
                ),
                (
                    1,
                    texture_storage_2d(TextureFormat::Rgba16Float, StorageTextureAccess::WriteOnly),
                ),
                (2, uniform_buffer::<ViewUniform>(true)),
                (
                    10,
                    texture_2d(TextureSampleType::Float { filterable: true }),
                ),
                (11, sampler(SamplerBindingType::Filtering)),
                (12, uniform_buffer::<GpuAtmosphere>(true)),
            ),
        ),
    );

    commands.insert_resource(PathtracerPipelines {
        scene_bind_group_layout: scene_bindings.bind_group_layout.clone(),
        bind_group_layout,
        shader: load_embedded_asset!(asset_server.as_ref(), "pathtracer.wesl"),
        pipelines: HashMap::default(),
    });
}

pub fn pathtracer(
    view: ViewQuery<(
        &Pathtracer,
        &PathtracerAccumulationTexture,
        &ExtractedCamera,
        &ViewTarget,
        &ViewUniformOffset,
        Option<&AtmosphereTextures>,
        Option<&DynamicUniformIndex<GpuAtmosphere>>,
    )>,
    pathtracer_pipelines: Option<Res<PathtracerPipelines>>,
    experiment: Res<SolariExperiment>,
    pipeline_cache: Res<PipelineCache>,
    scene_bindings: Res<RaytracingSceneBindings>,
    view_uniforms: Res<ViewUniforms>,
    atmosphere_bindings: AtmosphereBindings,
    render_device: Res<RenderDevice>,
    mut ctx: RenderContext,
) {
    let (
        pathtracer_settings,
        accumulation_texture,
        camera,
        view_target,
        view_uniform_offset,
        atmosphere_textures,
        atmosphere_uniform_index,
    ) = view.into_inner();

    let Some(pathtracer_pipelines) = pathtracer_pipelines else {
        return;
    };
    let Some(&pipeline_id) = pathtracer_pipelines.pipelines.get(&*experiment) else {
        return;
    };

    let (Some(pipeline), Some(scene_bind_group), Some(viewport), Some(view_uniforms_binding)) = (
        pipeline_cache.get_ray_tracing_pipeline(pipeline_id),
        &scene_bindings.bind_group,
        camera.physical_viewport_size,
        view_uniforms.uniforms.binding(),
    ) else {
        return;
    };

    let atmosphere = atmosphere_bindings.view(atmosphere_textures, atmosphere_uniform_index);

    let bind_group = render_device.create_bind_group(
        "pathtracer_bind_group",
        &pipeline_cache.get_bind_group_layout(&pathtracer_pipelines.bind_group_layout),
        &BindGroupEntries::with_indices((
            (0, &accumulation_texture.0.default_view),
            (1, view_target.get_unsampled_color_attachment().view),
            (2, view_uniforms_binding),
            (10, atmosphere.transmittance_lut),
            (11, atmosphere.sampler),
            (12, atmosphere.uniform),
        )),
    );

    let command_encoder = ctx.command_encoder();

    if pathtracer_settings.reset {
        command_encoder.clear_texture(
            &accumulation_texture.0.texture,
            &ImageSubresourceRange::default(),
        );
    }

    let mut pass = command_encoder.begin_ray_tracing_pass(&RayTracingPassDescriptor {
        label: Some("pathtracer"),
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, scene_bind_group, &[]);
    pass.set_bind_group(
        1,
        &bind_group,
        &[view_uniform_offset.offset, atmosphere.offset],
    );
    pass.trace_rays(viewport.x, viewport.y, 1);
}
