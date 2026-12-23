//! Стены: каменные гряды, которые нельзя проплыть насквозь. Запах еды идёт сквозь них, поэтому плыть прямо
//! на запах значит упереться: стену надо заметить глазом и обойти.

use glam::Vec2;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::params::Params;
use crate::rng::Rng;
use crate::wrap_delta;

/// Половина толщины стены, px. Толще, чем клетка проходит за тик, поэтому проскочить её нельзя.
pub const WALL_RADIUS: f32 = 12.0;
/// Шаг карты расстояний, px.
const STEP: f32 = 10.0;

/// Прямой кусок гряды от `a` до `b`. Концы могут выходить за край карты: мир замкнут.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Wall {
    pub a: Vec2,
    pub b: Vec2,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Walls {
    pub list: Vec<Wall>,
    /// При каких `wall_density` и `wall_length` построены: изменились — стены ставятся заново.
    built_for: (f32, f32),
    /// Карта расстояний до ближайшей стены (внутри стены отрицательные). В сейв не идёт.
    #[serde(skip)]
    map: Vec<f32>,
    #[serde(skip)]
    n: usize,
    #[serde(skip)]
    cell: f32,
}

impl Walls {
    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    /// Привести стены к параметрам мира. Дёшево, если ничего не изменилось.
    pub fn update(&mut self, p: &Params, rng: &mut Rng) {
        let want = (p.wall_density, p.wall_length);
        if self.built_for != want {
            self.built_for = want;
            self.list.clear();
            self.map.clear();
            let area = (p.world_size / 1000.0).powi(2);
            let count = if p.wall_length > 0.0 { (p.wall_density * area).round() as usize } else { 0 };
            for _ in 0..count {
                self.add_ridge(p, rng);
            }
        }
        if self.map.is_empty() && !self.list.is_empty() {
            self.measure(p.world_size);
        }
    }

    /// Гряда из 1–3 кусков. Куски поворачивают в одну сторону, поэтому бывают и углы, и карманы.
    fn add_ridge(&mut self, p: &Params, rng: &mut Rng) {
        let parts = 1 + rng.below(3);
        let part = p.wall_length * rng.range(0.6, 1.4) / parts as f32;
        let mut angle = rng.range(0.0, std::f32::consts::TAU);
        let turn = rng.range(-1.2, 1.2);
        let mut a = Vec2::new(rng.range(0.0, p.world_size), rng.range(0.0, p.world_size));
        for _ in 0..parts {
            let b = a + Vec2::from_angle(angle) * part;
            self.list.push(Wall { a, b });
            a = b;
            angle += turn;
        }
    }

    /// Свои стены вместо случайных (для опытов и тестов).
    pub fn set(&mut self, list: Vec<Wall>, p: &Params) {
        self.list = list;
        self.built_for = (p.wall_density, p.wall_length);
        self.map.clear();
        self.measure(p.world_size);
    }

    fn measure(&mut self, world: f32) {
        self.n = (world / STEP).ceil() as usize;
        self.cell = world / self.n as f32;
        let (n, cell, list) = (self.n, self.cell, &self.list);
        self.map = (0..n * n)
            .into_par_iter()
            .map(|i| {
                let p = Vec2::new((i % n) as f32, (i / n) as f32) * cell;
                let to_wall = |s: &Wall| {
                    let along = s.b - s.a;
                    // Ближайшая копия стены на торе: отсчёт от её середины.
                    let d = wrap_delta(p - (s.a + s.b) * 0.5, world) + along * 0.5;
                    let t = (d.dot(along) / along.length_squared().max(1e-6)).clamp(0.0, 1.0);
                    (d - along * t).length()
                };
                list.iter().map(to_wall).fold(f32::MAX, f32::min).min(world) - WALL_RADIUS
            })
            .collect();
    }

    /// Расстояние от точки до поверхности ближайшей стены.
    pub fn distance(&self, p: Vec2) -> f32 {
        if self.map.is_empty() {
            return f32::MAX;
        }
        let n = self.n as i32;
        let f = p / self.cell;
        let (x0, y0) = (f.x.floor(), f.y.floor());
        let (tx, ty) = (f.x - x0, f.y - y0);
        let at = |dx: i32, dy: i32| {
            let (x, y) = ((x0 as i32 + dx).rem_euclid(n), (y0 as i32 + dy).rem_euclid(n));
            self.map[(y * n + x) as usize]
        };
        let low = at(0, 0) * (1.0 - tx) + at(1, 0) * tx;
        let high = at(0, 1) * (1.0 - tx) + at(1, 1) * tx;
        low * (1.0 - ty) + high * ty
    }

    /// Скорость с поправкой на стену: клетка радиуса `r` скользит вдоль камня, но не входит в него.
    pub fn stop(&self, pos: Vec2, vel: Vec2, r: f32) -> Vec2 {
        let next = pos + vel;
        let depth = r - self.distance(next);
        if depth <= 0.0 {
            return vel;
        }
        let h = 4.0;
        let dx = self.distance(next + Vec2::X * h) - self.distance(next - Vec2::X * h);
        let dy = self.distance(next + Vec2::Y * h) - self.distance(next - Vec2::Y * h);
        vel + Vec2::new(dx, dy).normalize_or_zero() * depth.min(3.0)
    }

    /// Насколько близко стена впереди: 0 — в пределах `range` её нет, 1 — вплотную.
    pub fn ahead(&self, pos: Vec2, dir: Vec2, range: f32) -> f32 {
        if self.map.is_empty() || range <= 0.0 {
            return 0.0;
        }
        let mut t = 0.0;
        for _ in 0..12 {
            let d = self.distance(pos + dir * t);
            if d < 3.0 {
                return 1.0 - t / range;
            }
            t += d;
            if t >= range {
                break;
            }
        }
        0.0
    }
}
