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
//! - `PERF_VARIANT_FILE=<path>`: polled 4 times a second; its contents are a `SolariExperiment`
//!   variant spec (see `bevy_solari::experiment`) applied to the running app.
//! - `PERF_SHOT_REQUEST=<path>`: polled likewise; when its contents (a png path) change, takes a
//!   screenshot to that path.

use bevy::{
    animation::AnimationPlayer,
    app::AppExit,
    camera::primitives::Aabb,
    diagnostic::DiagnosticsStore,
    prelude::*,
    render::view::screenshot::{save_to_disk, Screenshot},
    solari::{
        experiment::SolariExperiment,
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
            .add_systems(Update, (perf_force_settings, perf_drive).chain())
            .add_systems(Update, perf_variant_file);
    }
}

/// Applies the variant spec in `PERF_VARIANT_FILE` whenever the file's contents change.
fn perf_variant_file(
    mut commands: Commands,
    mut experiment: Option<ResMut<SolariExperiment>>,
    mut last: Local<Option<(Instant, String)>>,
    mut last_shot: Local<String>,
) {
    if last
        .as_ref()
        .is_some_and(|(polled, _)| polled.elapsed().as_secs_f64() < 0.25)
    {
        return;
    }
    if let Ok(request) = std::env::var("PERF_SHOT_REQUEST") {
        let shot = std::fs::read_to_string(&request)
            .unwrap_or_default()
            .trim()
            .to_string();
        if !shot.is_empty() && shot != *last_shot {
            *last_shot = shot.clone();
            commands
                .spawn(Screenshot::primary_window())
                .observe(save_to_disk(shot));
        }
    }
    let (Ok(path), Some(experiment)) = (std::env::var("PERF_VARIANT_FILE"), experiment.as_mut())
    else {
        return;
    };
    if last
        .as_ref()
        .is_some_and(|(polled, _)| polled.elapsed().as_secs_f64() < 0.25)
    {
        return;
    }
    let spec = std::fs::read_to_string(&path)
        .unwrap_or_default()
        .trim()
        .to_string();
    let changed = last.as_ref().is_none_or(|(_, previous)| *previous != spec);
    *last = Some((Instant::now(), spec.clone()));
    if !changed {
        return;
    }
    match SolariExperiment::parse(&spec) {
        Ok(variant) => {
            if **experiment != variant {
                info!("perf: variant {spec:?}");
                **experiment = variant;
            }
        }
        Err(error) => error!("perf: bad variant {spec:?}: {error}"),
    }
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
    let physical_size = std::env::var("PERF_WINDOW").ok().and_then(|v| {
        let (w, h) = v.split_once('x')?;
        Some((w.parse::<u32>().ok()?, h.parse::<u32>().ok()?))
    });
    for mut w in &mut windows {
        if w.present_mode != PresentMode::AutoNoVsync {
            w.present_mode = PresentMode::AutoNoVsync;
        }
        if let Some((width, height)) = physical_size
            && (w.resolution.physical_width() != width
                || w.resolution.physical_height() != height
                || w.resolution.scale_factor_override() != Some(1.0))
        {
            w.resolution.set_scale_factor_override(Some(1.0));
            w.resolution.set_physical_resolution(width, height);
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
    mirror_candidates: Query<(&MeshMaterial3d<StandardMaterial>, &Aabb, &GlobalTransform), With<RaytracingMesh3d>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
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
        // PERF_MIRROR=N: turn the N meshes with the largest world-space bounds into perfect white mirrors
        // (the mirror stress test from the PR 26177 review).
        if let Some(count) = std::env::var("PERF_MIRROR").ok().and_then(|v| v.parse::<usize>().ok()) {
            let mut sized: Vec<_> = mirror_candidates
                .iter()
                .map(|(material, aabb, transform)| {
                    let extents = transform.affine().matrix3 * Vec3::from(aabb.half_extents);
                    (extents.abs().element_sum(), material.0.id())
                })
                .collect();
            sized.sort_by(|a, b| b.0.total_cmp(&a.0));
            for (_, id) in sized.into_iter().take(count) {
                if let Some(mut material) = materials.get_mut(id) {
                    material.base_color = Color::WHITE;
                    material.base_color_texture = None;
                    material.metallic = 1.0;
                    material.perceptual_roughness = 0.0;
                    material.metallic_roughness_texture = None;
                }
            }
            println!("perf: mirrored the {count} largest meshes");
        }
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
        // also the `terminate_stats` variant's per-frame counters
        if !path.ends_with("/elapsed_gpu") && !path.contains("/terminate_stats_") {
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
        state.samples.entry(path.to_string()).or_default().extend(new);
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
