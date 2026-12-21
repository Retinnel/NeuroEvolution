//! Цвета: линейные RGB (могут быть > 1 — тогда работает bloom).

use sim::{Cell, CellType};

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum ColorMode {
    #[default]
    Type,
    Lineage,
    Energy,
    Activity,
}

impl ColorMode {
    pub const ALL: [ColorMode; 4] = [ColorMode::Type, ColorMode::Lineage, ColorMode::Energy, ColorMode::Activity];
    pub fn name(self) -> &'static str {
        match self {
            ColorMode::Type => "Тип клетки",
            ColorMode::Lineage => "Родословная",
            ColorMode::Energy => "Энергия",
            ColorMode::Activity => "Нейроактивность",
        }
    }
}

pub fn type_rgb(t: CellType) -> [f32; 3] {
    match t {
        CellType::Stem => [0.75, 0.75, 0.8],
        CellType::Photo => [0.22, 0.85, 0.30],
        CellType::Mouth => [1.0, 0.32, 0.18],
        CellType::Motor => [0.15, 0.65, 1.0],
        CellType::Sensor => [1.0, 0.85, 0.25],
        CellType::Neuron => [0.78, 0.38, 1.0],
        CellType::Armor => [0.42, 0.47, 0.58],
    }
}

pub fn type_rgb8(t: CellType) -> [u8; 3] {
    let c = type_rgb(t);
    [(c[0] * 255.0) as u8, (c[1] * 255.0) as u8, (c[2] * 255.0) as u8]
}

pub fn hsv(h: f32, s: f32, v: f32) -> [f32; 3] {
    let h = h.rem_euclid(1.0) * 6.0;
    let i = h.floor() as i32;
    let f = h - i as f32;
    let p = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));
    match i {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

/// Цвет клетки с учётом режима; нейроактивные клетки вспыхивают (HDR → bloom).
pub fn cell_rgba(c: &Cell, hue: f32, mode: ColorMode, max_energy: f32) -> [f32; 4] {
    let flash = if c.kind.is_neural() { 1.0 + 2.2 * c.act.max(0.0) } else { 1.0 };
    let rgb = match mode {
        ColorMode::Type => {
            let t = type_rgb(c.kind);
            [t[0] * flash, t[1] * flash, t[2] * flash]
        }
        ColorMode::Lineage => {
            let mut h = hsv(hue, 0.65, 0.95);
            // Тип всё равно чуть угадывается по яркости.
            let k = if c.kind == CellType::Photo { 0.8 } else { 1.0 } * flash;
            h.iter_mut().for_each(|v| *v *= k);
            h
        }
        ColorMode::Energy => {
            let e = (c.energy / max_energy).clamp(0.0, 1.0);
            [0.2 + 1.4 * e * e, 0.25 + 0.9 * e, 0.9 - 0.6 * e]
        }
        ColorMode::Activity => {
            let a = c.act;
            if a >= 0.0 { [0.15 + 2.5 * a, 0.12 + 1.4 * a * a, 0.2] } else { [0.12, 0.2 - 0.1 * a, 0.25 - 1.6 * a] }
        }
    };
    [rgb[0], rgb[1], rgb[2], 1.0]
}

/// Цвет активности для растра «кальциевой визуализации».
pub fn activity_rgb8(a: f32) -> [u8; 3] {
    if a.is_nan() {
        return [14, 14, 18];
    }
    let a = a.clamp(-1.0, 1.0);
    let f = |x: f32| (x.clamp(0.0, 1.0) * 255.0) as u8;
    if a >= 0.0 {
        [f(0.05 + 1.6 * a), f(-0.25 + 1.5 * a), f(0.08 + (a - 0.7) * 2.5)]
    } else {
        let b = -a;
        [f(0.05 + 0.1 * b), f(0.06 + 0.6 * b), f(0.1 + 1.2 * b)]
    }
}
