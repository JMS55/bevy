//! Env-gated profiling harness shared by the `solari` example and `zero_day` (profiling only,
//! not for commit). Does nothing unless `PERF=1`.
//!
//! - `PERF_RESTIR=0|1` forces `SolariLighting::restir`.
//! - `PERF_SEEK=<s>` seeks every `AnimationPlayer` to that time (zero_day film camera).
//! - Waits for a `RaytracingMesh3d` plus `PERF_LOAD_SECS` (default 15) for textures, then pauses
//!   `Time<Virtual>` so the camera and emissive animation are frozen.
//! - `PERF_READY_FILE=<path>` is written once frozen and warmed up (for Nsight GPU Trace).
//! - `PERF_OUT=<csv>` measures `PERF_SECS` (default 6) of `*/elapsed_gpu` medians after
//!   `PERF_WARMUP` (default 4) seconds, appends a row per span tagged `PERF_LABEL`, and exits.
//!
//! Quality capture, with `CAPTURE_DIR=<dir>` (TEMPORARY, for the world cache A/B):
//! - The camera renders to a `CAPTURE_RES` (default 960x540) Rgba32Float image with
//!   `Tonemapping::None`, no DLSS, no bloom and the UI hidden.
//! - `CAPTURE_PATHTRACER=1` swaps `SolariLighting` for the reference `Pathtracer`.
//! - After the freeze and `PERF_WARMUP`, `CAPTURE_FRAMES` (default 256) frames are read back.
//!   `mean.npy` and `m2.npy` (mean of squares) are written to the directory, plus `trace.csv`
//!   with each frame's mean luminance, then the app exits.
//! - `CAPTURE_CHANGE=sun_off|cut` changes the scene `CAPTURE_CHANGE_FRAME` (default 32) frames into
//!   the capture: `sun_off` hides every directional light, `cut` seeks every `AnimationPlayer` to
//!   `CAPTURE_CUT_SEEK` (the zero_day film camera). With a change, the means only cover the frames
//!   from `CAPTURE_SETTLE_FRAMES` (default 128) after the change onwards.
//! - `CAPTURE_NO_EMISSIVE=1` turns off every emissive material and punctual light at the freeze,
//!   leaving the sun and sky (the pathtracer only converges in Bistro without the string lights).

#[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
use bevy::anti_alias::dlss::{Dlss, DlssRayReconstructionFeature};
use bevy::{
    animation::AnimationPlayer,
    app::AppExit,
    camera::RenderTarget,
    core_pipeline::tonemapping::Tonemapping,
    diagnostic::DiagnosticsStore,
    post_process::bloom::Bloom,
    prelude::*,
    render::{
        gpu_readback::{Readback, ReadbackComplete},
        render_resource::{TextureFormat, TextureUsages},
        view::screenshot::{save_to_disk, Screenshot},
    },
    solari::{
        pathtracer::Pathtracer,
        prelude::{RaytracingMesh3d, SolariLighting},
    },
    window::{PresentMode, PrimaryWindow, WindowOccluded},
};
use std::{collections::HashMap, io::Write as _, time::Instant};

pub struct PerfHarnessPlugin;

impl Plugin for PerfHarnessPlugin {
    fn build(&self, app: &mut App) {
        if std::env::var("PERF").as_deref() != Ok("1") {
            return;
        }
        app.init_resource::<PerfState>()
            .add_systems(Update, (perf_force_settings, perf_drive).chain());
        if std::env::var("CAPTURE_DIR").is_ok() {
            app.init_resource::<CaptureState>()
                .add_systems(Update, (capture_setup, capture_drive.after(perf_drive)));
        }
    }
}

/// Whether the quality capture renders with the reference pathtracer. The app must add
/// `PathtracingPlugin` itself, after `SolariPlugins`.
pub fn capture_pathtracer() -> bool {
    std::env::var("PERF").as_deref() == Ok("1")
        && std::env::var("CAPTURE_DIR").is_ok()
        && std::env::var("CAPTURE_PATHTRACER").as_deref() == Ok("1")
}

#[derive(Component)]
struct CaptureConfigured;

#[derive(Resource, Default)]
struct CaptureState {
    size: UVec2,
    /// Readbacks so far while capturing
    frames: u32,
    started: bool,
    changed: bool,
    emissive_removed: bool,
    done: bool,
    accumulated: u32,
    sum: Vec<f64>,
    sum_sq: Vec<f64>,
    trace: Vec<f64>,
}

fn env_u32(name: &str, default: u32) -> u32 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn capture_setup(
    mut state: ResMut<CaptureState>,
    cameras: Query<Entity, (With<Camera3d>, Without<CaptureConfigured>)>,
    ui: Query<Entity, (With<Node>, Without<ChildOf>)>,
    mut images: ResMut<Assets<Image>>,
    mut commands: Commands,
) {
    for entity in &ui {
        commands.entity(entity).insert(Visibility::Hidden);
    }
    for entity in &cameras {
        let (width, height) = std::env::var("CAPTURE_RES")
            .ok()
            .and_then(|v| {
                let (w, h) = v.split_once('x')?;
                Some((w.parse().ok()?, h.parse().ok()?))
            })
            .unwrap_or((960, 540));
        state.size = UVec2::new(width, height);

        let mut image = Image::new_target_texture(width, height, TextureFormat::Rgba32Float, None);
        image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
        let image = images.add(image);

        let mut camera = commands.entity(entity);
        camera
            .insert((
                RenderTarget::Image(image.clone().into()),
                Tonemapping::None,
                CaptureConfigured,
            ))
            .remove::<Bloom>();
        #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
        camera.remove::<Dlss<DlssRayReconstructionFeature>>();
        if capture_pathtracer() {
            camera
                .remove::<SolariLighting>()
                .insert(Pathtracer::default());
        }

        commands
            .spawn(Readback::texture(image))
            .observe(capture_readback);
        println!("capture: rendering to a {width}x{height} float image");
    }
}

fn capture_readback(event: On<ReadbackComplete>, mut state: ResMut<CaptureState>) {
    if !state.started || state.done {
        return;
    }
    let (width, height) = (state.size.x as usize, state.size.y as usize);
    // Rows are padded to 256 bytes
    let row_bytes = (width * 16).next_multiple_of(256);
    if event.data.len() < row_bytes * height {
        return;
    }
    if state.sum.is_empty() {
        state.sum = vec![0.0; width * height * 3];
        state.sum_sq = vec![0.0; width * height * 3];
    }

    let settle = if std::env::var("CAPTURE_CHANGE").is_ok() {
        env_u32("CAPTURE_CHANGE_FRAME", 32) + env_u32("CAPTURE_SETTLE_FRAMES", 128)
    } else {
        0
    };
    let accumulate = state.frames >= settle;
    let mut luminance_sum = 0.0;
    let CaptureState { sum, sum_sq, .. } = &mut *state;
    for y in 0..height {
        let row = &event.data[y * row_bytes..y * row_bytes + width * 16];
        for x in 0..width {
            let mut rgb = [0.0f64; 3];
            for (c, value) in rgb.iter_mut().enumerate() {
                let o = x * 16 + c * 4;
                let v = f32::from_le_bytes([row[o], row[o + 1], row[o + 2], row[o + 3]]) as f64;
                *value = if v.is_finite() { v } else { 0.0 };
            }
            luminance_sum += 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
            if accumulate {
                let i = (y * width + x) * 3;
                for c in 0..3 {
                    sum[i + c] += rgb[c];
                    sum_sq[i + c] += rgb[c] * rgb[c];
                }
            }
        }
    }
    if accumulate {
        state.accumulated += 1;
    }
    state.trace.push(luminance_sum / (width * height) as f64);
    state.frames += 1;
}

fn write_npy(path: &std::path::Path, data: &[f64], scale: f64, height: u32, width: u32) {
    let mut header =
        format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({height}, {width}, 3), }}");
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
    bytes.extend_from_slice(&(header.len() as u16).to_le_bytes());
    bytes.extend_from_slice(header.as_bytes());
    for v in data {
        bytes.extend_from_slice(&((v * scale) as f32).to_le_bytes());
    }
    std::fs::write(path, bytes).unwrap();
}

fn capture_drive(
    perf: Res<PerfState>,
    mut state: ResMut<CaptureState>,
    mut lights: Query<&mut Visibility, With<DirectionalLight>>,
    punctual_lights: Query<Entity, Or<(With<PointLight>, With<SpotLight>, With<RectLight>)>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut players: Query<&mut AnimationPlayer>,
    mut exit: MessageWriter<AppExit>,
    mut commands: Commands,
) {
    if perf.frozen.is_some()
        && !state.emissive_removed
        && std::env::var("CAPTURE_NO_EMISSIVE").as_deref() == Ok("1")
    {
        state.emissive_removed = true;
        for (_, material) in materials.iter_mut() {
            material.emissive = LinearRgba::BLACK;
        }
        for entity in &punctual_lights {
            commands.entity(entity).insert(Visibility::Hidden);
        }
        println!("capture: emissives and punctual lights off");
    }
    if !perf.ready_written || state.done {
        return;
    }
    state.started = true;

    let change = std::env::var("CAPTURE_CHANGE").ok();
    if let Some(change) = &change
        && !state.changed
        && state.frames >= env_u32("CAPTURE_CHANGE_FRAME", 32)
    {
        state.changed = true;
        match change.as_str() {
            "sun_off" => {
                for mut visibility in &mut lights {
                    *visibility = Visibility::Hidden;
                }
            }
            "cut" => {
                let seek: f32 = std::env::var("CAPTURE_CUT_SEEK")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0.0);
                for mut player in &mut players {
                    for (_, animation) in player.playing_animations_mut() {
                        animation.seek_to(seek);
                    }
                }
            }
            other => println!("capture: unknown CAPTURE_CHANGE {other}"),
        }
        println!("capture: applied {change} at frame {}", state.frames);
    }

    if state.accumulated < env_u32("CAPTURE_FRAMES", 256) {
        return;
    }
    state.done = true;

    let dir = std::path::PathBuf::from(std::env::var("CAPTURE_DIR").unwrap());
    std::fs::create_dir_all(&dir).unwrap();
    let n = state.accumulated as f64;
    let (w, h) = (state.size.x, state.size.y);
    write_npy(&dir.join("mean.npy"), &state.sum, 1.0 / n, h, w);
    write_npy(&dir.join("m2.npy"), &state.sum_sq, 1.0 / n, h, w);
    let mut trace = String::from("frame,mean_luminance\n");
    for (i, v) in state.trace.iter().enumerate() {
        trace.push_str(&format!("{i},{v}\n"));
    }
    std::fs::write(dir.join("trace.csv"), trace).unwrap();
    println!(
        "capture: wrote {} frames to {}",
        state.accumulated,
        dir.display()
    );
    exit.write(AppExit::Success);
}

fn env_f64(name: &str, default: f64) -> f64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

#[derive(Resource, Default)]
struct PerfState {
    scene_seen: Option<Instant>,
    frozen: Option<Instant>,
    ready_written: bool,
    window: i64,
    /// Set when the window got minimized/occluded; the current measurement is thrown away.
    disturbed: bool,
    samples: HashMap<String, Vec<f64>>,
    last_seen: HashMap<String, Instant>,
}

fn perf_force_settings(
    mut state: ResMut<PerfState>,
    mut cameras: Query<&mut SolariLighting>,
    mut windows: Query<&mut Window, With<PrimaryWindow>>,
    mut occluded: MessageReader<WindowOccluded>,
) {
    // A minimized window stops rendering, so restore it and discard the measurement in progress.
    for event in occluded.read() {
        if event.occluded {
            state.disturbed = true;
            for mut w in &mut windows {
                w.set_minimized(false);
                w.focused = true;
            }
            println!("perf: window occluded, restoring it and discarding the current measurement");
        }
    }
    if let Ok(v) = std::env::var("PERF_RESTIR") {
        let restir = v == "1";
        for mut s in &mut cameras {
            if s.restir != restir {
                s.restir = restir;
            }
        }
    }
    if let Some(b) = std::env::var("SOLARI_MAX_BOUNCES").ok().and_then(|v| v.parse::<u32>().ok()) {
        for mut s in &mut cameras {
            if s.max_bounces != b {
                s.max_bounces = b;
            }
        }
    }
    if let Some(d) = std::env::var("SOLARI_WC_GI_DIST").ok().and_then(|v| v.parse::<f32>().ok()) {
        for mut s in &mut cameras {
            if s.world_cache_max_gi_ray_distance != d {
                s.world_cache_max_gi_ray_distance = d;
            }
        }
    }
    if let Some(b) = std::env::var("SOLARI_WC_FORCE_OPAQUE").ok() {
        let b = b == "1";
        for mut s in &mut cameras {
            if s.world_cache_force_opaque != b {
                s.world_cache_force_opaque = b;
            }
        }
    }
    for mut w in &mut windows {
        if w.present_mode != PresentMode::AutoNoVsync {
            w.present_mode = PresentMode::AutoNoVsync;
        }
    }
}

fn perf_drive(
    mut state: ResMut<PerfState>,
    meshes: Query<(), With<RaytracingMesh3d>>,
    mut players: Query<&mut AnimationPlayer>,
    mut time: ResMut<Time<Virtual>>,
    diagnostics: Res<DiagnosticsStore>,
    mut exit: MessageWriter<AppExit>,
    mut commands: Commands,
) {
    let now = Instant::now();
    if state.scene_seen.is_none() {
        if meshes.is_empty() {
            return;
        }
        state.scene_seen = Some(now);
    }
    let load = env_f64("PERF_LOAD_SECS", 15.0);
    if state.frozen.is_none() {
        if now.duration_since(state.scene_seen.unwrap()).as_secs_f64() < load {
            return;
        }
        if let Ok(seek) = std::env::var("PERF_SEEK") {
            let seek: f32 = seek.parse().unwrap_or(0.0);
            for mut player in &mut players {
                for (_, anim) in player.playing_animations_mut() {
                    anim.seek_to(seek);
                }
            }
        }
        time.pause();
        state.frozen = Some(now);
        println!("perf: frozen");
        return;
    }
    if state.disturbed {
        state.disturbed = false;
        state.frozen = Some(now);
        state.window = 0;
        state.samples.clear();
        state.last_seen.clear();
        return;
    }
    let since = now.duration_since(state.frozen.unwrap()).as_secs_f64();
    let warmup = env_f64("PERF_WARMUP", 4.0);
    if since < warmup {
        return;
    }
    if !state.ready_written {
        state.ready_written = true;
        if let Ok(path) = std::env::var("PERF_READY_FILE") {
            let _ = std::fs::write(path, "ready");
        }
        if let Ok(path) = std::env::var("PERF_SHOT") {
            commands
                .spawn(Screenshot::primary_window())
                .observe(save_to_disk(path));
        }
        println!("perf: ready");
    }
    let Ok(out) = std::env::var("PERF_OUT") else {
        return;
    };
    let start = state.frozen.unwrap() + std::time::Duration::from_secs_f64(warmup);
    for diagnostic in diagnostics.iter() {
        let path = diagnostic.path().as_str();
        // GPU times, plus the world cache's cell counts
        if !path.ends_with("/elapsed_gpu") && !path.ends_with("_count") {
            continue;
        }
        let seen = *state.last_seen.get(path).unwrap_or(&start);
        let mut latest = seen;
        let mut new = Vec::new();
        for m in diagnostic.measurements().filter(|m| m.time > seen) {
            new.push(m.value);
            latest = latest.max(m.time);
        }
        state.last_seen.insert(path.to_string(), latest);
        state
            .samples
            .entry(path.to_string())
            .or_default()
            .extend(new);
    }
    // Continuous mode for hot reload A/B: every PERF_PERIOD seconds, write medians of that window
    // tagged with the contents of PERF_LABEL_FILE, and keep running.
    let period = env_f64("PERF_PERIOD", 0.0);
    if period > 0.0 {
        let window = ((since - warmup) / period).floor() as i64;
        if window <= state.window {
            return;
        }
        state.window = window;
    } else if since < warmup + env_f64("PERF_SECS", 6.0) {
        return;
    }
    let label = match std::env::var("PERF_LABEL_FILE") {
        Ok(path) => std::fs::read_to_string(path)
            .unwrap_or_default()
            .trim()
            .to_string(),
        Err(_) => std::env::var("PERF_LABEL").unwrap_or_default(),
    };
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&out)
        .unwrap();
    let mut rows: Vec<_> = state.samples.iter_mut().collect();
    rows.sort_by(|a, b| a.0.cmp(b.0));
    for (path, samples) in rows {
        if samples.is_empty() {
            continue;
        }
        samples.sort_by(f64::total_cmp);
        let median = samples[samples.len() / 2];
        let p10 = samples[samples.len() / 10];
        let p90 = samples[samples.len() * 9 / 10];
        writeln!(
            file,
            "{label},{path},{median:.4},{p10:.4},{p90:.4},{}",
            samples.len()
        )
        .unwrap();
        println!("perf: {path} median {median:.3} ms (n={})", samples.len());
        samples.clear();
    }
    if period == 0.0 {
        exit.write(AppExit::Success);
    }
}
