//! Среда: сетка питательных веществ и поле света.

use glam::Vec2;
use serde::{Deserialize, Serialize};

use crate::params::Params;
use crate::rng::{hash01, Rng};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Field {
    pub n: usize,
    pub cell: f32,
    pub data: Vec<f32>,
}

impl Field {
    pub fn new(world: f32, cell: f32, value: f32) -> Self {
        let n = (world / cell).ceil() as usize;
        Self { n, cell: world / n as f32, data: vec![value; n * n] }
    }

    #[inline]
    pub fn index(&self, p: Vec2) -> usize {
        let n = self.n as i32;
        let x = ((p.x / self.cell) as i32).rem_euclid(n);
        let y = ((p.y / self.cell) as i32).rem_euclid(n);
        y as usize * self.n + x as usize
    }

    #[inline]
    pub fn at(&self, p: Vec2) -> f32 {
        self.data[self.index(p)]
    }

    /// Билинейная выборка (по тору).
    pub fn sample(&self, p: Vec2) -> f32 {
        let n = self.n as i32;
        let fx = p.x / self.cell - 0.5;
        let fy = p.y / self.cell - 0.5;
        let x0 = fx.floor();
        let y0 = fy.floor();
        let tx = fx - x0;
        let ty = fy - y0;
        let x0 = x0 as i32;
        let y0 = y0 as i32;
        let g = |x: i32, y: i32| self.data[(y.rem_euclid(n) * n + x.rem_euclid(n)) as usize];
        let a = g(x0, y0) * (1.0 - tx) + g(x0 + 1, y0) * tx;
        let b = g(x0, y0 + 1) * (1.0 - tx) + g(x0 + 1, y0 + 1) * tx;
        a * (1.0 - ty) + b * ty
    }

    pub fn add(&mut self, p: Vec2, v: f32) {
        let i = self.index(p);
        self.data[i] += v;
    }

    pub fn total(&self) -> f32 {
        self.data.iter().sum()
    }

    pub fn diffuse(&mut self, rate: f32) {
        let n = self.n;
        let src = self.data.clone();
        for y in 0..n {
            let ym = (y + n - 1) % n;
            let yp = (y + 1) % n;
            for x in 0..n {
                let xm = (x + n - 1) % n;
                let xp = (x + 1) % n;
                let c = src[y * n + x];
                let lap = src[y * n + xm] + src[y * n + xp] + src[ym * n + x] + src[yp * n + x] - 4.0 * c;
                self.data[y * n + x] = c + rate * 0.25 * lap;
            }
        }
    }
}

/// «Солнечное пятно», медленно дрейфующее по фигуре Лиссажу.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LightSpot {
    pub amp: f32,
    pub sigma: f32,
    pub wx: f32,
    pub wy: f32,
    pub phx: f32,
    pub phy: f32,
    pub ax: f32,
    pub ay: f32,
}

impl LightSpot {
    pub fn random(rng: &mut Rng, world: f32) -> Self {
        Self {
            amp: rng.range(0.7, 1.2),
            // На большой карте пятна не растут: просторнее мир, а не больше света.
            sigma: rng.range(0.07, 0.16) * world.min(1600.0),
            wx: std::f32::consts::TAU / rng.range(15_000.0, 60_000.0),
            wy: std::f32::consts::TAU / rng.range(15_000.0, 60_000.0),
            phx: rng.range(0.0, std::f32::consts::TAU),
            phy: rng.range(0.0, std::f32::consts::TAU),
            ax: rng.range(0.15, 0.45) * world,
            ay: rng.range(0.15, 0.45) * world,
        }
    }

    pub fn center(&self, t: f32, world: f32) -> Vec2 {
        Vec2::new(
            world * 0.5 + self.ax * (self.wx * t + self.phx).sin(),
            world * 0.5 + self.ay * (self.wy * t + self.phy).sin(),
        )
    }
}

/// «Жерло»: точечный источник питательных веществ. Живёт ограниченное время, плавно
/// разгорается и гаснет, потом появляется в другом месте. Вокруг него за счёт диффузии и
/// распада пищи стоит градиент, по которому сенсоры могут найти еду. При `vent_speed` > 0
/// жерло ещё и дрейфует: сидячая колония со временем остаётся без еды.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Vent {
    pub pos: Vec2,
    pub age: u32,
    pub life: u32,
}

impl Vent {
    pub fn random(rng: &mut Rng, world: f32, life_mean: u32) -> Self {
        let life = ((life_mean as f32 * rng.range(0.5, 1.5)) as u32).max(10);
        Self { pos: Vec2::new(rng.range(0.0, world), rng.range(0.0, world)), age: 0, life }
    }

    /// Сила 0..1: разгорается за первые 15% жизни и гаснет за последние 15%.
    pub fn strength(&self) -> f32 {
        let t = self.age as f32 / self.life.max(1) as f32;
        (t / 0.15).min((1.0 - t) / 0.15).clamp(0.0, 1.0)
    }

    /// Скорость дрейфа, px за тик. Жерло плывёт по плавной извилистой дуге, у каждого свои курс и
    /// темп (0.5..1.5 от `speed`). Всё это выводится из номера жерла `k` и его срока жизни, поэтому
    /// хранить в сохранении нечего.
    pub fn velocity(&self, k: usize, speed: f32) -> Vec2 {
        let h = |n: u64| hash01(self.life as u64, k as u64 * 4 + n);
        let tau = std::f32::consts::TAU;
        let turn = 1.2 * (tau * (self.age as f32 / 5000.0 + h(1))).sin();
        Vec2::from_angle(tau * h(0) + turn) * speed * (0.5 + h(2))
    }
}

/// Кусок еды, выброшенный жерлом.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Chunk {
    pub pos: Vec2,
    pub vel: Vec2,
    pub food: f32,
}

impl Chunk {
    /// Какую долю скорости кусок сохраняет за тик.
    pub const GLIDE: f32 = 0.98;
    /// Быстрее этого (px за тик) кусок не ухватить: иначе выгодно сидеть у жерла и ловить их на вылете.
    pub const CATCH: f32 = 1.0;

    /// Бросок из `pos` не дальше `throw`: куски ложатся по кругу равномерно, кроме самой середины.
    pub fn thrown(rng: &mut Rng, pos: Vec2, food: f32, throw: f32) -> Self {
        let far = throw * rng.range(0.1, 1.0).sqrt();
        let dir = Vec2::from_angle(rng.range(0.0, std::f32::consts::TAU));
        Self { pos, vel: dir * far * (1.0 - Self::GLIDE), food: food * rng.range(0.5, 1.5) }
    }

    pub fn radius(&self) -> f32 {
        (1.6 * self.food.max(0.0).sqrt()).clamp(2.5, 14.0)
    }
}

pub fn day_factor(params: &Params, tick: u64) -> f32 {
    let phase = (tick as f32 / params.day_length) * std::f32::consts::TAU;
    let d = 0.5 + 0.5 * phase.sin();
    params.night_light + (1.0 - params.night_light) * d
}

/// Пересчёт поля света в сетку.
pub fn compute_light(light: &mut Field, spots: &[LightSpot], params: &Params, tick: u64) {
    let world = params.world_size;
    let t = tick as f32 * params.spot_speed;
    let day = day_factor(params, tick);
    let centers: Vec<Vec2> = spots.iter().map(|s| s.center(t, world)).collect();
    let n = light.n;
    for y in 0..n {
        for x in 0..n {
            let p = Vec2::new((x as f32 + 0.5) * light.cell, (y as f32 + 0.5) * light.cell);
            let mut l = params.light_base;
            for (s, c) in spots.iter().zip(&centers) {
                let d = crate::wrap_delta(p - *c, world);
                l += s.amp * (-d.length_squared() / (2.0 * s.sigma * s.sigma)).exp();
            }
            light.data[y * n + x] = l.min(1.5) * day;
        }
    }
}
