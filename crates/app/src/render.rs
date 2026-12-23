//! Отрисовка мира: одна динамическая сетка на все клетки (квады с процедурной текстурой клетки),
//! одна на связи, текстура среды и гизмо-слой нервной системы выбранного организма.

use bevy::asset::RenderAssetUsages;
use bevy::camera::visibility::NoFrustumCulling;
use bevy::mesh::Indices;
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, PrimitiveTopology, TextureDimension, TextureFormat};
use bevy::sprite_render::AlphaMode2d;
use sim::walls::{Wall, WALL_RADIUS};
use sim::{wrap_delta, CellType};

use crate::palette::{cell_rgba, type_rgb, ColorMode};
use crate::runner::SimState;

#[derive(Resource)]
pub struct ViewSettings {
    pub color_mode: ColorMode,
    pub show_bonds: bool,
    pub show_field: bool,
    pub show_light: bool,
    pub show_nervous: bool,
}

impl Default for ViewSettings {
    fn default() -> Self {
        Self { color_mode: ColorMode::Type, show_bonds: true, show_field: true, show_light: true, show_nervous: true }
    }
}

#[derive(Resource)]
pub struct RenderHandles {
    cells: Handle<Mesh>,
    bonds: Handle<Mesh>,
    field: Handle<Image>,
    field_sprite: Entity,
    walls: Handle<Mesh>,
    /// Какие стены сейчас в сетке `walls`: пересобирается, только когда они изменились.
    drawn_walls: Vec<Wall>,
    frame: u64,
}

/// Квад вокруг клетки больше её тела: в текстуре есть ореол.
const QUAD_SCALE: f32 = 1.9;
/// Цвет куска еды: такого же нет ни у одного типа клеток.
const CHUNK_RGBA: [f32; 4] = [1.0, 0.62, 0.72, 0.9];

fn empty_mesh() -> Mesh {
    let mut m = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    m.insert_attribute(Mesh::ATTRIBUTE_POSITION, vec![[0.0f32; 3]; 3]);
    m.insert_attribute(Mesh::ATTRIBUTE_UV_0, vec![[0.0f32; 2]; 3]);
    m.insert_attribute(Mesh::ATTRIBUTE_COLOR, vec![[0.0f32; 4]; 3]);
    m.insert_indices(Indices::U32(vec![0, 1, 2]));
    m
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Процедурная «клетка»: мембрана ярче, цитоплазма темнее, ядро, мягкий ореол.
fn cell_texture(size: u32) -> Image {
    let mut data = Vec::with_capacity((size * size * 4) as usize);
    let body = 1.0 / QUAD_SCALE;
    for y in 0..size {
        for x in 0..size {
            let fx = (x as f32 + 0.5) / size as f32 * 2.0 - 1.0;
            let fy = (y as f32 + 0.5) / size as f32 * 2.0 - 1.0;
            let r = (fx * fx + fy * fy).sqrt();
            let inside = 1.0 - smoothstep(body - 0.04, body, r);
            let rim = smoothstep(body * 0.62, body * 0.95, r) * inside;
            let nucleus = 1.0 - smoothstep(body * 0.18, body * 0.32, r);
            let shade = (0.42 + 0.58 * rim + 0.35 * nucleus).min(1.0);
            let halo = 0.22 * (1.0 - smoothstep(body, 1.0, r)).powf(1.6) * (1.0 - inside);
            let alpha = (inside * 0.92 + halo).min(1.0);
            let v = if inside > 0.01 { shade } else { 1.0 };
            data.extend_from_slice(&[(v * 255.0) as u8, (v * 255.0) as u8, (v * 255.0) as u8, (alpha * 255.0) as u8]);
        }
    }
    Image::new(
        Extent3d { width: size, height: size, depth_or_array_layers: 1 },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    )
}

pub fn setup_render(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<ColorMaterial>>,
    mut images: ResMut<Assets<Image>>,
    sim: Res<SimState>,
) {
    let w = sim.world.params.world_size;
    let tex = images.add(cell_texture(64));
    let cells = meshes.add(empty_mesh());
    let bonds = meshes.add(empty_mesh());
    let cell_mat = materials.add(ColorMaterial {
        color: Color::WHITE,
        alpha_mode: AlphaMode2d::Blend,
        texture: Some(tex),
        ..default()
    });
    let bond_mat = materials.add(ColorMaterial { color: Color::WHITE, alpha_mode: AlphaMode2d::Blend, ..default() });
    commands.spawn((Mesh2d(bonds.clone()), MeshMaterial2d(bond_mat), Transform::from_xyz(0.0, 0.0, 1.0), NoFrustumCulling));
    commands.spawn((Mesh2d(cells.clone()), MeshMaterial2d(cell_mat), Transform::from_xyz(0.0, 0.0, 2.0), NoFrustumCulling));

    let walls = meshes.add(empty_mesh());
    let wall_mat = materials.add(ColorMaterial { color: Color::WHITE, alpha_mode: AlphaMode2d::Opaque, ..default() });
    commands.spawn((
        Mesh2d(walls.clone()),
        MeshMaterial2d(wall_mat),
        Transform::from_xyz(0.0, 0.0, 0.5),
        NoFrustumCulling,
    ));

    let n = sim.world.nutrients.n as u32;
    let field = images.add(Image::new(
        Extent3d { width: n, height: n, depth_or_array_layers: 1 },
        TextureDimension::D2,
        vec![0; (n * n * 4) as usize],
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    ));
    let field_sprite = commands
        .spawn((
            Sprite { image: field.clone(), custom_size: Some(Vec2::splat(w)), ..default() },
            Transform::from_xyz(w * 0.5, w * 0.5, 0.0),
        ))
        .id();
    commands.insert_resource(RenderHandles {
        cells,
        bonds,
        field,
        field_sprite,
        walls,
        drawn_walls: Vec::new(),
        frame: 0,
    });
}

pub fn update_cells(
    sim: Res<SimState>,
    mut handles: ResMut<RenderHandles>,
    mut meshes: ResMut<Assets<Mesh>>,
    view: Res<ViewSettings>,
) {
    handles.frame += 1;
    let world = &sim.world;
    let ws = world.params.world_size;
    let max_e = world.params.max_energy;
    let n = world.alive_count;
    let mut pos: Vec<[f32; 3]> = Vec::with_capacity(n * 4);
    let mut uv: Vec<[f32; 2]> = Vec::with_capacity(n * 4);
    let mut col: Vec<[f32; 4]> = Vec::with_capacity(n * 4);
    let mut idx: Vec<u32> = Vec::with_capacity(n * 6);
    let mut colors: Vec<[f32; 4]> = vec![[0.0; 4]; world.cells.len()];

    let mut quad = |p: Vec2, s: f32, rgba: [f32; 4]| {
        let base = pos.len() as u32;
        let (x, y) = (p.x, p.y);
        pos.extend_from_slice(&[[x - s, y - s, 0.0], [x + s, y - s, 0.0], [x + s, y + s, 0.0], [x - s, y + s, 0.0]]);
        uv.extend_from_slice(&[[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]);
        col.extend_from_slice(&[rgba; 4]);
        idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    };
    // Куски еды — в той же сетке, но первыми: клетки рисуются поверх.
    for c in &world.chunks {
        quad(c.pos, c.radius() * QUAD_SCALE, CHUNK_RGBA);
    }
    for (i, c) in world.cells.iter().enumerate() {
        if !c.alive {
            continue;
        }
        let hue = world.genomes[c.genome as usize].as_ref().map(|g| g.g.hue).unwrap_or(0.0);
        let rgba = cell_rgba(c, hue, view.color_mode, max_e);
        colors[i] = rgba;
        quad(c.pos, c.radius() * QUAD_SCALE, rgba);
    }
    if pos.is_empty() {
        return;
    }
    if let Some(mut m) = meshes.get_mut(&handles.cells) {
        m.insert_attribute(Mesh::ATTRIBUTE_POSITION, pos);
        m.insert_attribute(Mesh::ATTRIBUTE_UV_0, uv);
        m.insert_attribute(Mesh::ATTRIBUTE_COLOR, col);
        m.insert_indices(Indices::U32(idx));
    }

    // Связи.
    let mut pos: Vec<[f32; 3]> = Vec::new();
    let mut col: Vec<[f32; 4]> = Vec::new();
    let mut idx: Vec<u32> = Vec::new();
    if view.show_bonds {
        for (i, c) in world.cells.iter().enumerate() {
            if !c.alive {
                continue;
            }
            for b in &c.bonds {
                if (b.idx as usize) < i {
                    continue;
                }
                let o = &world.cells[b.idx as usize];
                let p0 = c.pos;
                let p1 = c.pos + wrap_delta(o.pos - c.pos, ws);
                let d = (p1 - p0).normalize_or_zero();
                let nrm = Vec2::new(-d.y, d.x) * 1.1;
                let ca = colors[i];
                let cb = colors[b.idx as usize];
                let k = 0.55;
                let ca = [ca[0] * k, ca[1] * k, ca[2] * k, 0.75];
                let cb = [cb[0] * k, cb[1] * k, cb[2] * k, 0.75];
                let base = pos.len() as u32;
                pos.extend_from_slice(&[
                    [p0.x + nrm.x, p0.y + nrm.y, 0.0],
                    [p0.x - nrm.x, p0.y - nrm.y, 0.0],
                    [p1.x - nrm.x, p1.y - nrm.y, 0.0],
                    [p1.x + nrm.x, p1.y + nrm.y, 0.0],
                ]);
                col.extend_from_slice(&[ca, ca, cb, cb]);
                idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
        }
    }
    if pos.is_empty() {
        pos = vec![[0.0; 3]; 3];
        col = vec![[0.0; 4]; 3];
        idx = vec![0, 1, 2];
    }
    let uv = vec![[0.5f32, 0.5]; pos.len()];
    if let Some(mut m) = meshes.get_mut(&handles.bonds) {
        m.insert_attribute(Mesh::ATTRIBUTE_POSITION, pos);
        m.insert_attribute(Mesh::ATTRIBUTE_UV_0, uv);
        m.insert_attribute(Mesh::ATTRIBUTE_COLOR, col);
        m.insert_indices(Indices::U32(idx));
    }
}

/// Стены: каждый кусок гряды — полоса с круглыми концами. Светлая кромка, тёмная середина.
pub fn update_walls(sim: Res<SimState>, mut handles: ResMut<RenderHandles>, mut meshes: ResMut<Assets<Mesh>>) {
    let list = &sim.world.walls.list;
    if *list == handles.drawn_walls {
        return;
    }
    let ws = sim.world.params.world_size;
    let mut pos: Vec<[f32; 3]> = Vec::new();
    let mut col: Vec<[f32; 4]> = Vec::new();
    let mut idx: Vec<u32> = Vec::new();
    let layers = [(WALL_RADIUS, [0.20, 0.24, 0.32, 1.0], 0.0), (WALL_RADIUS - 2.5, [0.045, 0.055, 0.08, 1.0], 0.1)];
    for (r, color, z) in layers {
        for s in list {
            // Мир замкнут: у стены на краю карты рисуется и вторая половина, с другой стороны.
            let (lo, hi) = (s.a.min(s.b) - r, s.a.max(s.b) + r);
            for (sx, sy) in (-1..=1).flat_map(|y| (-1..=1).map(move |x| (x, y))) {
                let shift = Vec2::new(sx as f32, sy as f32) * ws;
                if (lo + shift).max_element() > ws || (hi + shift).min_element() < 0.0 {
                    continue;
                }
                let along = (s.b - s.a).normalize_or(Vec2::X);
                let base = pos.len() as u32;
                const ARC: usize = 8;
                for (centre, dir) in [(s.b, along), (s.a, -along)] {
                    for k in 0..=ARC {
                        let turn = (k as f32 / ARC as f32 - 0.5) * std::f32::consts::PI;
                        let p = centre + shift + Vec2::from_angle(turn).rotate(dir) * r;
                        pos.push([p.x, p.y, z]);
                        col.push(color);
                    }
                }
                let count = pos.len() as u32 - base;
                for k in 1..count - 1 {
                    idx.extend_from_slice(&[base, base + k, base + k + 1]);
                }
            }
        }
    }
    if pos.is_empty() {
        pos = vec![[0.0; 3]; 3];
        col = vec![[0.0; 4]; 3];
        idx = vec![0, 1, 2];
    }
    let uv = vec![[0.5f32, 0.5]; pos.len()];
    if let Some(mut m) = meshes.get_mut(&handles.walls) {
        m.insert_attribute(Mesh::ATTRIBUTE_POSITION, pos);
        m.insert_attribute(Mesh::ATTRIBUTE_UV_0, uv);
        m.insert_attribute(Mesh::ATTRIBUTE_COLOR, col);
        m.insert_indices(Indices::U32(idx));
    }
    handles.drawn_walls = sim.world.walls.list.clone();
}

fn lin_to_srgb8(x: f32) -> u8 {
    let x = x.clamp(0.0, 1.0);
    let s = if x <= 0.003_130_8 { x * 12.92 } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 };
    (s * 255.0) as u8
}

/// Фон: питательные вещества (сине-зелёная муть) + свет (тёплые пятна).
pub fn update_field(
    sim: Res<SimState>,
    handles: Res<RenderHandles>,
    mut images: ResMut<Assets<Image>>,
    view: Res<ViewSettings>,
    mut sprite: Query<(&mut Visibility, &mut Sprite, &mut Transform)>,
) {
    let ws = sim.world.params.world_size;
    if let Ok((mut v, mut s, mut tf)) = sprite.get_mut(handles.field_sprite) {
        // Загружен мир другого размера: фон растягивается под него.
        if s.custom_size != Some(Vec2::splat(ws)) {
            s.custom_size = Some(Vec2::splat(ws));
            tf.translation = Vec3::new(ws * 0.5, ws * 0.5, 0.0);
        }
        let want = if view.show_field || view.show_light { Visibility::Visible } else { Visibility::Hidden };
        if *v != want {
            *v = want;
        }
    }
    if handles.frame % 10 != 1 {
        return;
    }
    let world = &sim.world;
    let n = world.nutrients.n;
    let cap = world.params.nutrient_cap.max(1e-3);
    let Some(mut img) = images.get_mut(&handles.field) else { return };
    if img.width() != n as u32 {
        img.resize(Extent3d { width: n as u32, height: n as u32, depth_or_array_layers: 1 });
    }
    let Some(data) = img.data.as_mut() else { return };
    for y in 0..n {
        for x in 0..n {
            let i = y * n + x;
            let nu = if view.show_field { (world.nutrients.data[i] / cap).clamp(0.0, 2.0) } else { 0.0 };
            let li = if view.show_light { world.light.data[i].clamp(0.0, 1.5) } else { 0.0 };
            let r = 0.006 + 0.075 * li * li + 0.004 * nu;
            let g = 0.008 + 0.055 * li * li + 0.030 * nu;
            let b = 0.016 + 0.012 * li + 0.034 * nu;
            // Изображение хранится сверху вниз, мир — снизу вверх.
            let o = ((n - 1 - y) * n + x) * 4;
            data[o] = lin_to_srgb8(r);
            data[o + 1] = lin_to_srgb8(g);
            data[o + 2] = lin_to_srgb8(b);
            data[o + 3] = 255;
        }
    }
}

/// Нервная система выбранного организма поверх мира: синапсы, бегущие импульсы, новые связи.
pub fn draw_selection(sim: Res<SimState>, view: Res<ViewSettings>, time: Res<Time>, mut gizmos: Gizmos) {
    let world = &sim.world;
    let ws = world.params.world_size;
    gizmos.rect_2d(Isometry2d::from_translation(Vec2::splat(ws * 0.5)), Vec2::splat(ws), Color::srgba(0.3, 0.4, 0.6, 0.35));
    if view.show_field {
        // Жерла: кольцо, которое пульсирует и тускнеет вместе с силой жерла.
        let t = time.elapsed_secs();
        for v in &world.vents {
            let s = v.strength();
            if s <= 0.0 {
                continue;
            }
            let r = 10.0 + 3.0 * (t * 2.0 + v.pos.x * 0.01).sin();
            gizmos.circle_2d(Isometry2d::from_translation(v.pos), r, Color::linear_rgba(0.6, 2.2, 1.2, 0.25 + 0.6 * s));
        }
    }
    let Some(sel) = &sim.selected else { return };
    let t = time.elapsed_secs();
    for &m in &sel.members {
        let c = &world.cells[m as usize];
        let rc = type_rgb(c.kind);
        if c.kind.is_neural() {
            gizmos.circle_2d(
                Isometry2d::from_translation(c.pos),
                c.radius() + 1.5,
                Color::linear_rgba(rc[0], rc[1], rc[2], 0.35 + 0.65 * c.act.abs()),
            );
        }
        if !view.show_nervous {
            continue;
        }
        for s in &c.syn {
            let Some(pre) = world.resolve(s.pre) else { continue };
            let a = pre.pos;
            let b = pre.pos + wrap_delta(c.pos - pre.pos, ws);
            let fresh = world.tick.saturating_sub(s.born) < 400 && s.born > 0;
            let strength = (s.w.abs() * 0.35).min(1.0);
            let color = if fresh {
                Color::linear_rgba(0.4, 2.5, 0.8, 0.9)
            } else if s.w >= 0.0 {
                Color::linear_rgba(1.6, 0.8, 0.25, 0.15 + 0.6 * strength)
            } else {
                Color::linear_rgba(0.3, 0.6, 1.8, 0.15 + 0.6 * strength)
            };
            gizmos.line_2d(a, b, color);
            if pre.act > 0.2 {
                let h = ((s.pre.idx as f32 * 0.618 + m as f32 * 0.317) % 1.0) as f32;
                let f = (t * 1.3 + h).fract();
                let p = a.lerp(b, f);
                gizmos.circle_2d(Isometry2d::from_translation(p), 0.9, Color::linear_rgba(2.5, 2.2, 1.6, pre.act));
            }
        }
    }
    if let Some(f) = sel.focus.and_then(|f| world.resolve(f)) {
        gizmos.circle_2d(Isometry2d::from_translation(f.pos), f.radius() + 4.0, Color::linear_rgba(3.0, 3.0, 3.0, 1.0));
    }
    let _ = CellType::Stem;
}
