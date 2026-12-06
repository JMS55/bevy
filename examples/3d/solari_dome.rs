//! TEMPORARY repro for bevyengine/bevy#26610 (never commit): a small street block enclosed by an inward-facing
//! emissive sphere, 40 m in radius, with an HDR equirectangular emissive texture, as the only light.
//!
//! Env knobs:
//! - `DOME_FLOOR_TEXTURED=1`: the floor uses a base color checker texture instead of a flat grey.
//! - `DOME_EMISSIVE_FLAT=1`: the sphere's emission is a constant (no texture), to separate texture effects.
//! - `DOME_DOUBLE_SIDED=1`: the sphere's material is double sided.

use bevy::{
    asset::RenderAssetUsages,
    camera::CameraMainTextureUsages,
    mesh::{Indices, VertexAttributeValues},
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat, TextureUsages},
    solari::{pathtracer::Pathtracer, prelude::{RaytracingMesh3d, SolariLighting}},
};

/// f32 to IEEE half bits, round to nearest (inputs here are finite, non-negative and well within half range).
fn f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mantissa = bits & 0x7f_ffff;
    if value == 0.0 || exponent <= 0 {
        return sign;
    }
    if exponent >= 31 {
        return sign | 0x7c00;
    }
    let half = sign | ((exponent as u16) << 10) | (mantissa >> 13) as u16;
    // Round to nearest
    half + (((mantissa >> 12) & 1) as u16)
}

fn env_flag(name: &str) -> bool {
    std::env::var(name).as_deref() == Ok("1")
}

/// HDR equirectangular "environment seen from the street": bright sky, a small very bright sun, dark facades below.
fn dome_texture() -> Image {
    let (width, height) = (1024u32, 512u32);
    let mut data = Vec::with_capacity((width * height * 8) as usize);
    let sun_dir = Vec3::new(0.4, 0.75, -0.5).normalize();
    for y in 0..height {
        for x in 0..width {
            let u = (x as f32 + 0.5) / width as f32;
            let v = (y as f32 + 0.5) / height as f32;
            let phi = u * core::f32::consts::TAU;
            let theta = v * core::f32::consts::PI; // 0 = top
            let dir = Vec3::new(theta.sin() * phi.cos(), theta.cos(), theta.sin() * phi.sin());
            let elevation = dir.y;
            let mut rgb = if elevation > 0.25 {
                // Sky
                Vec3::new(0.35, 0.55, 1.0) * (0.6 + 0.4 * elevation)
            } else {
                // Facades: dark, with brighter "windows" in a grid
                let window = ((u * 64.0).fract() < 0.3) && ((v * 32.0).fract() < 0.4);
                if window { Vec3::new(0.25, 0.22, 0.18) } else { Vec3::new(0.03, 0.025, 0.02) }
            };
            if dir.dot(sun_dir) > 0.9995 {
                rgb = Vec3::splat(400.0);
            }
            for c in [rgb.x, rgb.y, rgb.z, 1.0] {
                data.extend_from_slice(&f16_bits(c).to_le_bytes());
            }
        }
    }
    Image::new(
        Extent3d { width, height, depth_or_array_layers: 1 },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba16Float,
        RenderAssetUsages::RENDER_WORLD,
    )
}

/// A UV sphere seen from inside: normals point inwards and the winding is flipped to match.
fn inward_sphere(radius: f32) -> Mesh {
    let mut mesh = Sphere::new(radius).mesh().uv(96, 48);
    if let Some(VertexAttributeValues::Float32x3(normals)) = mesh.attribute_mut(Mesh::ATTRIBUTE_NORMAL) {
        for n in normals.iter_mut() {
            *n = [-n[0], -n[1], -n[2]];
        }
    }
    if let Some(Indices::U32(indices)) = mesh.indices_mut() {
        for tri in indices.chunks_exact_mut(3) {
            tri.swap(1, 2);
        }
    } else if let Some(Indices::U16(indices)) = mesh.indices_mut() {
        for tri in indices.chunks_exact_mut(3) {
            tri.swap(1, 2);
        }
    }
    mesh.with_generated_tangents().unwrap()
}

pub fn setup_dome(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
    asset_server: Res<AssetServer>,
) {
    let pathtracer = std::env::args().any(|a| a == "--pathtracer");

    let sphere = inward_sphere(40.0);
    let triangles = sphere.indices().map_or(0, |i| i.len() / 3);
    println!("dome: sphere has {triangles} triangles");
    let sphere = meshes.add(sphere);
    let emissive_texture = (!env_flag("DOME_EMISSIVE_FLAT")).then(|| images.add(dome_texture()));
    let emissive_strength = 2000.0;
    commands
        .spawn((
            RaytracingMesh3d(sphere.clone()),
            MeshMaterial3d(materials.add(StandardMaterial {
                base_color: Color::BLACK,
                emissive: LinearRgba::rgb(1.0, 1.0, 1.0) * emissive_strength,
                emissive_texture,
                double_sided: env_flag("DOME_DOUBLE_SIDED"),
                cull_mode: None,
                ..default()
            })),
        ))
        .insert_if(Mesh3d(sphere), || !pathtracer);

    // Street block: floor, two kerbs, two walls
    let floor_material = if env_flag("DOME_FLOOR_TEXTURED") {
        materials.add(StandardMaterial {
            base_color_texture: Some(asset_server.load("textures/uv_checker_bw.png")),
            perceptual_roughness: 0.9,
            ..default()
        })
    } else {
        materials.add(StandardMaterial {
            base_color: Color::linear_rgb(0.4, 0.4, 0.4),
            perceptual_roughness: 0.9,
            ..default()
        })
    };
    let wall_material = materials.add(StandardMaterial {
        base_color: Color::linear_rgb(0.5, 0.45, 0.4),
        perceptual_roughness: 0.8,
        ..default()
    });
    let floor = meshes.add(Plane3d::default().mesh().size(20.0, 20.0).build().with_generated_tangents().unwrap());
    let cube = meshes.add(Cuboid::default().mesh().build().with_generated_tangents().unwrap());
    commands
        .spawn((RaytracingMesh3d(floor.clone()), MeshMaterial3d(floor_material)))
        .insert_if(Mesh3d(floor), || !pathtracer);
    for (translation, scale) in [
        (Vec3::new(-6.0, 0.1, 0.0), Vec3::new(0.4, 0.2, 20.0)),
        (Vec3::new(6.0, 0.1, 0.0), Vec3::new(0.4, 0.2, 20.0)),
        (Vec3::new(-9.0, 4.0, 0.0), Vec3::new(1.0, 8.0, 20.0)),
        (Vec3::new(9.0, 4.0, 0.0), Vec3::new(1.0, 8.0, 20.0)),
    ] {
        commands
            .spawn((
                RaytracingMesh3d(cube.clone()),
                MeshMaterial3d(wall_material.clone()),
                Transform::from_translation(translation).with_scale(scale),
            ))
            .insert_if(Mesh3d(cube.clone()), || !pathtracer);
    }

    let mut camera = commands.spawn((
        Camera3d::default(),
        Camera { clear_color: ClearColorConfig::Custom(Color::BLACK), ..default() },
        Transform::from_xyz(0.0, 2.0, 9.0).looking_at(Vec3::new(0.0, 0.0, -2.0), Vec3::Y),
        CameraMainTextureUsages::default().with(TextureUsages::STORAGE_BINDING),
        Msaa::Off,
    ));
    if pathtracer {
        camera.insert(Pathtracer::default());
    } else {
        camera.insert(SolariLighting::default());
    }
}
