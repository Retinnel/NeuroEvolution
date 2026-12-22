//! Чертёж тела: какие клетки, где стоят и в каком порядке растут. Часть генома.
//!
//! Места лежат на сотовой сетке. Место `k > 0` всегда соседствует с одним из более ранних, поэтому
//! любое начало списка — связный кусок: из первых мест состоит спора, из неё дорастает всё тело.

use std::collections::VecDeque;

use glam::Vec2;
use serde::{Deserialize, Serialize};

use crate::genome::CellType;
use crate::rng::Rng;

/// У клетки нет места в чертеже: она живёт, но не делится.
pub const NO_SLOT: u16 = u16::MAX;
/// Расстояние между соседними местами: два обычных радиуса клетки.
pub const SPACING: f32 = 10.0;

const DIRS: [(i8, i8); 6] = [(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)];

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Slot {
    pub q: i8,
    pub r: i8,
    pub kind: CellType,
}

impl Slot {
    pub fn pos(self) -> Vec2 {
        Vec2::new(self.q as f32 + self.r as f32 * 0.5, self.r as f32 * 0.75f32.sqrt()) * SPACING
    }

    pub fn touches(self, o: Slot) -> bool {
        DIRS.contains(&(o.q - self.q, o.r - self.r))
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Plan(pub Vec<Slot>);

fn random_kind(rng: &mut Rng) -> CellType {
    // Стволовой клетке во взрослом теле делать нечего.
    CellType::from_index(1 + rng.below(CellType::ALL.len() - 1))
}

impl Plan {
    /// Случайное маленькое тело: вокруг клетки-кормилицы или, у каждого четвёртого, вокруг простейшего пловца
    /// (мотор, напротив него глаз, по бокам рты). Сам собой глаз напротив мотора выпадает слишком редко,
    /// а дальше пловец соревнуется на равных: не выгоден — вымрет.
    pub fn random(rng: &mut Rng, max: usize) -> Self {
        let kind = if rng.chance(0.55) { CellType::Photo } else { CellType::Mouth };
        let mut plan = Self(vec![Slot { q: 0, r: 0, kind }]);
        if max >= 4 && rng.chance(0.25) {
            let swimmer =
                [(0, 0, CellType::Motor), (1, 0, CellType::Sensor), (0, 1, CellType::Mouth), (1, -1, CellType::Mouth)];
            plan = Self(swimmer.map(|(q, r, kind)| Slot { q, r, kind }).to_vec());
        }
        for _ in 0..rng.below(6) {
            plan.add(rng, max);
        }
        plan
    }

    pub fn at(&self, q: i8, r: i8) -> Option<usize> {
        self.0.iter().position(|s| (s.q, s.r) == (q, r))
    }

    /// Куда смотрит место `k` в целом теле: прочь от соседей. Окружённое место никуда не смотрит.
    pub fn outward(&self, k: usize) -> Option<Vec2> {
        let here = self.0[k];
        let near = self.0.iter().filter(|s| s.touches(here));
        (-near.map(|s| s.pos() - here.pos()).sum::<Vec2>()).try_normalize()
    }

    /// Держится ли порядок роста: каждое место касается одного из предыдущих.
    pub fn is_connected(&self) -> bool {
        (1..self.0.len()).all(|k| self.0[..k].iter().any(|s| s.touches(self.0[k])))
    }

    /// Одна мутация. Половина правок повторяется зеркально: так возникает двусторонняя симметрия.
    pub fn mutate(&mut self, rng: &mut Rng, max: usize) {
        let x = rng.f32();
        if x < 0.35 {
            self.add(rng, max);
        } else if x < 0.7 {
            let k = rng.below(self.0.len());
            let kind = random_kind(rng);
            self.0[k].kind = kind;
            if rng.chance(0.5) {
                if let Some(m) = self.at(self.0[k].q + self.0[k].r, -self.0[k].r) {
                    self.0[m].kind = kind;
                }
            }
        } else {
            // Убрать место или передвинуть его в начало роста (а значит, ближе к споре).
            let mut next = self.clone();
            let k = rng.below(self.0.len());
            let s = next.0.remove(k);
            if x > 0.9 {
                next.0.insert(rng.below(k + 1), s);
            }
            if !next.0.is_empty() && next.is_connected() {
                *self = next;
            }
        }
    }

    fn add(&mut self, rng: &mut Rng, max: usize) {
        let host = self.0[rng.below(self.0.len())];
        let (dq, dr) = DIRS[rng.below(DIRS.len())];
        let kind = if rng.chance(0.4) { host.kind } else { random_kind(rng) };
        let mirrored = rng.chance(0.5);
        let (q, r) = (host.q + dq, host.r + dr);
        let mut put = |q: i8, r: i8| {
            let s = Slot { q, r, kind };
            let fits = q.unsigned_abs() < 40 && r.unsigned_abs() < 40;
            if self.0.len() < max && fits && self.at(q, r).is_none() && self.0.iter().any(|o| o.touches(s)) {
                self.0.push(s);
            }
        };
        put(q, r);
        if mirrored {
            put(q + r, -r);
        }
    }

    /// Чертёж по живому телу (для миров, где чертежей ещё не было): обход по связям от клетки `root`.
    /// `bonds(i)` — соседи клетки: номер, тип и смещение. Возвращает чертёж и номер клетки каждого места.
    pub fn from_body(
        root: usize,
        kind: CellType,
        max: usize,
        bonds: impl Fn(usize) -> Vec<(usize, CellType, Vec2)>,
    ) -> (Self, Vec<usize>) {
        let mut plan = Self(vec![Slot { q: 0, r: 0, kind }]);
        let mut cells = vec![root];
        let mut queue = VecDeque::from([0usize]);
        while let Some(k) = queue.pop_front() {
            for (j, kind, d) in bonds(cells[k]) {
                if plan.0.len() >= max || cells.contains(&j) {
                    continue;
                }
                let here = plan.0[k];
                let free = DIRS
                    .iter()
                    .map(|&(dq, dr)| Slot { q: here.q + dq, r: here.r + dr, kind })
                    .filter(|s| s.q.unsigned_abs() < 40 && s.r.unsigned_abs() < 40 && plan.at(s.q, s.r).is_none())
                    .max_by(|a, b| (a.pos() - here.pos()).dot(d).total_cmp(&(b.pos() - here.pos()).dot(d)));
                if let Some(s) = free {
                    plan.0.push(s);
                    cells.push(j);
                    queue.push_back(plan.0.len() - 1);
                }
            }
        }
        (plan, cells)
    }
}
