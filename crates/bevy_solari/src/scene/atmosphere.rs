use bevy_ecs::{
    resource::Resource,
    system::{Res, SystemParam},
    world::{FromWorld, World},
};
use bevy_pbr::{
    resources::{AtmosphereTextures, GpuAtmosphere},
    GpuAtmosphereSettings, LinearSampler,
};
use bevy_render::{
    render_resource::{
        BindingResource, Buffer, BufferInitDescriptor, BufferUsages, Sampler, ShaderType,
        TextureView,
    },
    renderer::RenderDevice,
    texture::FallbackImage,
    uniform::{ComponentUniforms, DynamicUniformIndex},
};

/// Zeroed [`GpuAtmosphere`] or [`GpuAtmosphereSettings`] uniform for views without an atmosphere.
#[derive(Resource)]
pub struct AtmosphereFallbackUniform(Buffer);

impl FromWorld for AtmosphereFallbackUniform {
    fn from_world(world: &mut World) -> Self {
        let render_device = world.resource::<RenderDevice>();
        let size = GpuAtmosphere::min_size().max(GpuAtmosphereSettings::min_size());
        Self(
            render_device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("solari_atmosphere_fallback"),
                contents: &vec![0; size.get() as usize],
                usage: BufferUsages::UNIFORM,
            }),
        )
    }
}

/// Binds a view's atmosphere for `scene/atmosphere.wesl`.
#[derive(SystemParam)]
pub struct AtmosphereBindings<'w> {
    uniforms: Option<Res<'w, ComponentUniforms<GpuAtmosphere>>>,
    settings_uniforms: Option<Res<'w, ComponentUniforms<GpuAtmosphereSettings>>>,
    linear_sampler: Res<'w, LinearSampler>,
    fallback_image: Res<'w, FallbackImage>,
    fallback_uniform: Res<'w, AtmosphereFallbackUniform>,
}

/// The resources a view binds for `scene/atmosphere.wesl`, or fallbacks if the view has no atmosphere.
/// `offset` is the dynamic offset of `uniform`.
pub struct ViewAtmosphereBindings<'a> {
    pub transmittance_lut: &'a TextureView,
    pub sampler: &'a Sampler,
    pub uniform: BindingResource<'a>,
    pub offset: u32,
}

/// A view's aerial-view LUT and settings, or fallbacks if the view has no atmosphere.
/// `settings_offset` is the dynamic offset of `settings`.
pub struct AerialViewBindings<'a> {
    pub lut: &'a TextureView,
    pub settings: BindingResource<'a>,
    pub settings_offset: u32,
}

impl AtmosphereBindings<'_> {
    /// Falls back to a zeroed uniform for views without an atmosphere.
    pub fn view<'a>(
        &'a self,
        textures: Option<&'a AtmosphereTextures>,
        uniform_index: Option<&DynamicUniformIndex<GpuAtmosphere>>,
    ) -> ViewAtmosphereBindings<'a> {
        let (transmittance_lut, uniform, offset) = match (
            textures,
            uniform_index,
            self.uniforms.as_ref().and_then(|u| u.binding()),
        ) {
            (Some(textures), Some(uniform_index), Some(uniform)) => (
                &textures.transmittance_lut.default_view,
                uniform,
                uniform_index.index(),
            ),
            _ => (
                &self.fallback_image.d2.texture_view,
                self.fallback_uniform.0.as_entire_binding(),
                0,
            ),
        };

        ViewAtmosphereBindings {
            transmittance_lut,
            sampler: &self.linear_sampler.0,
            uniform,
            offset,
        }
    }

    /// Falls back to a zeroed uniform for views without an atmosphere.
    pub fn aerial_view<'a>(
        &'a self,
        textures: Option<&'a AtmosphereTextures>,
        settings_index: Option<&DynamicUniformIndex<GpuAtmosphereSettings>>,
    ) -> AerialViewBindings<'a> {
        let (lut, settings, settings_offset) = match (
            textures,
            settings_index,
            self.settings_uniforms.as_ref().and_then(|u| u.binding()),
        ) {
            (Some(textures), Some(settings_index), Some(settings)) => (
                &textures.aerial_view_lut.default_view,
                settings,
                settings_index.index(),
            ),
            _ => (
                &self.fallback_image.d3.texture_view,
                self.fallback_uniform.0.as_entire_binding(),
                0,
            ),
        };

        AerialViewBindings {
            lut,
            settings,
            settings_offset,
        }
    }
}
