//! Камера: зум колесом к курсору, панорама правой/средней кнопкой или WASD, слежение за организмом.

use bevy::core_pipeline::tonemapping::{DebandDither, Tonemapping};
use bevy::input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll, MouseScrollUnit};
use bevy::post_process::bloom::Bloom;
use bevy::prelude::*;
use bevy::window::PrimaryWindow;
use bevy::camera::visibility::RenderLayers;
use bevy::camera::CameraOutputMode;
use bevy::render::render_resource::BlendState;
use bevy_egui::input::EguiWantsInput;
use bevy_egui::{EguiGlobalSettings, PrimaryEguiContext};
use sim::wrap_delta;

use crate::runner::SimState;

#[derive(Component)]
pub struct MainCamera;

pub fn setup_camera(mut commands: Commands, sim: Res<SimState>, mut egui_settings: ResMut<EguiGlobalSettings>) {
    let w = sim.world.params.world_size;
    // Интерфейс рисуется отдельной камерой поверх: постобработка (bloom/tonemapping)
    // основной HDR-камеры иначе затирает egui.
    egui_settings.auto_create_primary_context = false;
    commands.spawn((
        Camera2d,
        PrimaryEguiContext,
        Camera {
            order: 1,
            output_mode: CameraOutputMode::Write {
                blend_state: Some(BlendState::ALPHA_BLENDING),
                clear_color: ClearColorConfig::None,
            },
            clear_color: ClearColorConfig::Custom(Color::NONE),
            ..default()
        },
        RenderLayers::none(),
    ));
    commands.spawn((
        Camera2d,
        MainCamera,
        Camera { clear_color: ClearColorConfig::Custom(Color::srgb(0.01, 0.012, 0.022)), ..default() },
        Tonemapping::TonyMcMapface,
        Bloom { intensity: 0.22, ..Bloom::NATURAL },
        DebandDither::Enabled,
        Transform::from_xyz(w * 0.5, w * 0.5, 0.0),
        Projection::Orthographic(OrthographicProjection { scale: w * 0.00106, ..OrthographicProjection::default_2d() }),
    ));
}

fn cursor_world(window: &Window, camera: &Camera, gt: &GlobalTransform) -> Option<Vec2> {
    let cursor = window.cursor_position()?;
    camera.viewport_to_world_2d(gt, cursor).ok()
}

#[allow(clippy::too_many_arguments)]
pub fn camera_control(
    cam: Single<(&mut Transform, &mut Projection, &Camera, &GlobalTransform), With<MainCamera>>,
    window: Single<&Window, With<PrimaryWindow>>,
    scroll: Res<AccumulatedMouseScroll>,
    motion: Res<AccumulatedMouseMotion>,
    buttons: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    egui_input: Res<EguiWantsInput>,
    sim: Res<SimState>,
    time: Res<Time>,
) {
    let (mut tf, mut proj, camera, gt) = cam.into_inner();
    let Projection::Orthographic(ortho) = &mut *proj else { return };
    let pointer_free = !egui_input.wants_any_pointer_input();

    if pointer_free && scroll.delta.y != 0.0 {
        let dy = match scroll.unit {
            MouseScrollUnit::Line => scroll.delta.y,
            MouseScrollUnit::Pixel => scroll.delta.y / 40.0,
        };
        let before = cursor_world(&window, camera, gt);
        let factor = 0.87f32.powf(dy);
        ortho.scale = (ortho.scale * factor).clamp(0.05, 8.0);
        // Зум к курсору: точка под курсором остаётся на месте.
        if let Some(p) = before {
            let t = tf.translation.truncate();
            let nt = p + (t - p) * factor;
            tf.translation.x = nt.x;
            tf.translation.y = nt.y;
        }
    }
    if pointer_free && (buttons.pressed(MouseButton::Right) || buttons.pressed(MouseButton::Middle)) {
        tf.translation.x -= motion.delta.x * ortho.scale;
        tf.translation.y += motion.delta.y * ortho.scale;
    }
    if !egui_input.wants_any_keyboard_input() {
        let mut d = Vec2::ZERO;
        if keys.pressed(KeyCode::KeyW) || keys.pressed(KeyCode::ArrowUp) {
            d.y += 1.0;
        }
        if keys.pressed(KeyCode::KeyS) || keys.pressed(KeyCode::ArrowDown) {
            d.y -= 1.0;
        }
        if keys.pressed(KeyCode::KeyA) || keys.pressed(KeyCode::ArrowLeft) {
            d.x -= 1.0;
        }
        if keys.pressed(KeyCode::KeyD) || keys.pressed(KeyCode::ArrowRight) {
            d.x += 1.0;
        }
        let v = d * 700.0 * ortho.scale * time.delta_secs();
        tf.translation.x += v.x;
        tf.translation.y += v.y;
    }

    if sim.follow {
        if let Some(sel) = &sim.selected {
            let world = &sim.world;
            let ws = world.params.world_size;
            if let Some(a) = world.resolve(sel.anchor) {
                let mut acc = Vec2::ZERO;
                for &m in &sel.members {
                    acc += wrap_delta(world.cells[m as usize].pos - a.pos, ws);
                }
                let center = a.pos + acc / sel.members.len().max(1) as f32;
                let cur = tf.translation.truncate();
                // По тору: двигаемся к ближайшей копии центра.
                let target = cur + wrap_delta(center - cur, ws);
                let k = 1.0 - (-6.0 * time.delta_secs()).exp();
                let nt = cur.lerp(target, k);
                tf.translation.x = nt.x;
                tf.translation.y = nt.y;
            }
        }
    }
    // Держим камеру внутри основной копии мира.
    let ws = sim.world.params.world_size;
    if tf.translation.x < 0.0 || tf.translation.x > ws || tf.translation.y < 0.0 || tf.translation.y > ws {
        if sim.follow {
            tf.translation.x = tf.translation.x.rem_euclid(ws);
            tf.translation.y = tf.translation.y.rem_euclid(ws);
        } else {
            tf.translation.x = tf.translation.x.clamp(-ws * 0.25, ws * 1.25);
            tf.translation.y = tf.translation.y.clamp(-ws * 0.25, ws * 1.25);
        }
    }
}

pub fn pick(
    cam: Single<(&Camera, &GlobalTransform, &Projection), With<MainCamera>>,
    window: Single<&Window, With<PrimaryWindow>>,
    buttons: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    egui_input: Res<EguiWantsInput>,
    mut sim: ResMut<SimState>,
) {
    if !egui_input.wants_any_keyboard_input() {
        if keys.just_pressed(KeyCode::Space) {
            sim.paused = !sim.paused;
        }
        if keys.just_pressed(KeyCode::KeyF) {
            sim.follow = !sim.follow;
        }
        if keys.just_pressed(KeyCode::Escape) {
            sim.selected = None;
            sim.follow = false;
        }
        if keys.just_pressed(KeyCode::KeyG) {
            sim.select_largest();
        }
        if keys.just_pressed(KeyCode::KeyN) {
            sim.select_most_neural();
        }
        if keys.just_pressed(KeyCode::Period) && sim.paused {
            sim.world.step();
            sim.refresh_selection();
        }
    }
    if !buttons.just_pressed(MouseButton::Left) || egui_input.wants_any_pointer_input() {
        return;
    }
    let (camera, gt, proj) = cam.into_inner();
    let scale = if let Projection::Orthographic(o) = proj { o.scale } else { 1.0 };
    let Some(p) = cursor_world(&window, camera, gt) else { return };
    let ws = sim.world.params.world_size;
    let p = Vec2::new(p.x.rem_euclid(ws), p.y.rem_euclid(ws));
    if let Some(i) = sim.world.nearest_cell(p, (12.0 * scale).max(8.0)) {
        let same_org = sim.selected.as_ref().is_some_and(|s| s.members.contains(&i));
        if same_org {
            let r = sim.world.cell_ref(i);
            if let Some(s) = sim.selected.as_mut() {
                s.focus = Some(r);
            }
        } else {
            sim.select_cell(i);
        }
    }
}
