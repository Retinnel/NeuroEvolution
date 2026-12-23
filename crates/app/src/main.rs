//! NeuroGame — симулятор возникновения многоклеточной жизни с эмерджентной нервной системой.
//!
//! Запуск: `cargo run --release -p neurogame [-- путь/к/миру.world]`

mod brain;
mod camera;
mod palette;
mod render;
mod runner;
mod ui;

use bevy::prelude::*;
use bevy::render::view::screenshot::{save_to_disk, Screenshot};
use bevy_egui::{EguiPlugin, EguiPrimaryContextPass};

fn main() {
    let load = std::env::args().nth(1);
    App::new()
        .add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "NeuroGame — эволюция многоклеточности".into(),
                resolution: (1280, 760).into(),
                position: WindowPosition::Centered(MonitorSelection::Primary),
                ..default()
            }),
            ..default()
        }))
        .add_plugins(EguiPlugin::default())
        .insert_resource(runner::SimState::new(load))
        .init_resource::<ui::UiState>()
        .init_resource::<render::ViewSettings>()
        .init_resource::<brain::BrainRecorder>()
        .add_systems(Startup, (camera::setup_camera, render::setup_render))
        .add_systems(
            Update,
            (
                camera::pick,
                brain::record,
                render::update_cells,
                render::update_field,
                render::update_walls,
                render::draw_selection,
                camera::camera_control,
            )
                .chain(),
        )
        .add_systems(First, runner::take_world)
        .add_systems(Last, runner::send_world)
        .add_systems(EguiPrimaryContextPass, ui::ui_system)
        .add_systems(Update, screenshots)
        .run();
}


/// F12 — скриншот в `screenshots/`.
/// `NG_AUTOTEST=путь.png` — через ~10 с выбрать «самый нервный» организм, снять скриншот и выйти
/// (проверка без участия человека).
fn screenshots(
    mut commands: Commands,
    keys: Res<ButtonInput<KeyCode>>,
    mut sim: ResMut<runner::SimState>,
    mut frame: Local<u32>,
) {
    *frame += 1;
    if keys.just_pressed(KeyCode::F12) {
        let path = format!("screenshots/neurogame-{}.png", sim.world.tick);
        let _ = std::fs::create_dir_all("screenshots");
        commands.spawn(Screenshot::primary_window()).observe(save_to_disk(path.clone()));
        sim.notify(format!("Скриншот: {path}"));
    }
    if let Ok(path) = std::env::var("NG_AUTOTEST") {
        match *frame {
            600 => sim.select_most_neural(),
            720 => {
                commands.spawn(Screenshot::primary_window()).observe(save_to_disk(path));
            }
            800 => {
                commands.write_message(AppExit::Success);
            }
            _ => {}
        }
    }
}
