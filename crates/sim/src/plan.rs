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

/// Дальше 40 мест от первой клетки тело не растёт.
fn in_range(q: i8, r: i8) -> bool {
    q.unsigned_abs() < 40 && r.unsigned_abs() < 40
}

fn random_kind(rng: &mut Rng) -> CellType {
    // Стволовой клетке во взрослом теле делать нечего.
    CellType::from_index(1 + rng.below(CellType::ALL.len() - 1))
}

impl Plan {
    /// Случайное маленькое тело: вокруг клетки-кормилицы или, у каждого четвёртого, вокруг простейшего пловца
    /// (мотор, напротив него глаз, по бокам рты). Сам собой глаз напротив мотора выпадает слишком редко,
    /// а дальше пловец соревнуется на равных: не выгоден — вымрет.
    pub fn random(rng: &mut Rng, max: usize, skin: bool) -> Self {
        let kind = if rng.chance(0.55) { CellType::Photo } else { CellType::Mouth };
        let mut plan = Self(vec![Slot { q: 0, r: 0, kind }]);
        if max >= 4 && rng.chance(0.25) {
            let swimmer =
                [(0, 0, CellType::Motor), (1, 0, CellType::Sensor), (0, 1, CellType::Mouth), (1, -1, CellType::Mouth)];
            plan = Self(swimmer.map(|(q, r, kind)| Slot { q, r, kind }).to_vec());
        }
        for _ in 0..rng.below(6) {
            let mut next = plan.clone();
            next.add(rng, max, skin);
            if !skin || next.buried_armor() == 0 {
                plan = next;
            }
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

    /// Сколько сторон каждого места открыто наружу. Полость внутри тела — не наружу.
    pub fn open_sides(&self) -> Vec<usize> {
        let (mut lo, mut hi) = ((0i32, 0i32), (0i32, 0i32));
        for s in &self.0 {
            lo = (lo.0.min(s.q as i32), lo.1.min(s.r as i32));
            hi = (hi.0.max(s.q as i32), hi.1.max(s.r as i32));
        }
        // Заливка снаружи по прямоугольнику с каймой в одну ячейку.
        let (w, h) = ((hi.0 - lo.0 + 3) as usize, (hi.1 - lo.1 + 3) as usize);
        let cell = |q: i32, r: i32| (r - lo.1 + 1) as usize * w + (q - lo.0 + 1) as usize;
        let mut body = vec![false; w * h];
        self.0.iter().for_each(|s| body[cell(s.q as i32, s.r as i32)] = true);
        let mut outside = vec![false; w * h];
        outside[0] = true;
        let mut queue = vec![(lo.0 - 1, lo.1 - 1)];
        while let Some((q, r)) = queue.pop() {
            for (dq, dr) in DIRS {
                let (q, r) = (q + dq as i32, r + dr as i32);
                let inside = q >= lo.0 - 1 && r >= lo.1 - 1 && q <= hi.0 + 1 && r <= hi.1 + 1;
                if inside && !body[cell(q, r)] && !outside[cell(q, r)] {
                    outside[cell(q, r)] = true;
                    queue.push((q, r));
                }
            }
        }
        let open = |s: &Slot| {
            DIRS.iter().filter(|(dq, dr)| outside[cell(s.q as i32 + *dq as i32, s.r as i32 + *dr as i32)]).count()
        };
        self.0.iter().map(open).collect()
    }

    /// Сколько брони спрятано: на поверхности у плиты открыты хотя бы две стороны.
    pub fn buried_armor(&self) -> usize {
        let armor = self.0.iter().zip(self.open_sides()).filter(|(s, _)| s.kind == CellType::Armor);
        armor.filter(|(_, open)| *open < 2).count()
    }

    /// Одна мутация. `skin` — броня только снаружи (`armor_skin`): правка, которая прячет её внутрь, не проходит.
    pub fn mutate(&mut self, rng: &mut Rng, max: usize, skin: bool) {
        let mut next = self.clone();
        if skin && rng.chance(0.08) {
            next.plate(rng, max);
        } else {
            next.change(rng, max, skin);
        }
        if !skin || next.buried_armor() <= self.buried_armor() {
            *self = next;
        }
    }

    /// Одеть кусок края в броню: закрыть плитами все открытые стороны одного места. Рты, моторы и глаза
    /// остаются голыми: закрытые, они не работают.
    fn plate(&mut self, rng: &mut Rng, max: usize) {
        let s = self.0[rng.below(self.0.len())];
        let twin = if rng.chance(0.5) { self.at(s.q + s.r, -s.r).map(|m| self.0[m]) } else { None };
        for s in [Some(s), twin].into_iter().flatten() {
            if matches!(s.kind, CellType::Armor | CellType::Mouth | CellType::Motor | CellType::Sensor) {
                continue;
            }
            for (dq, dr) in DIRS {
                let (q, r) = (s.q + dq, s.r + dr);
                if self.0.len() < max && in_range(q, r) && self.at(q, r).is_none() {
                    self.0.push(Slot { q, r, kind: CellType::Armor });
                }
            }
        }
    }

    /// Половина правок повторяется зеркально: так возникает двусторонняя симметрия.
    fn change(&mut self, rng: &mut Rng, max: usize, skin: bool) {
        let x = rng.f32();
        if x < 0.35 {
            self.add(rng, max, skin);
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

    fn add(&mut self, rng: &mut Rng, max: usize, skin: bool) {
        let host = self.0[rng.below(self.0.len())];
        let (dq, dr) = DIRS[rng.below(DIRS.len())];
        let kind = if rng.chance(0.4) { host.kind } else { random_kind(rng) };
        let mirrored = rng.chance(0.5);
        let (q, r) = (host.q + dq, host.r + dr);
        let mut put = |q: i8, r: i8| {
            let s = Slot { q, r, kind };
            if self.0.len() < max && in_range(q, r) && self.at(q, r).is_none() && self.0.iter().any(|o| o.touches(s)) {
                self.0.push(s);
                if skin {
                    self.push_armor_out();
                }
            }
        };
        put(q, r);
        if mirrored {
            put(q + r, -r);
        }
    }

    /// Последнее место заслонило броню — они меняются ролями: тело растёт под бронёй, а не поверх неё.
    fn push_armor_out(&mut self) {
        let last = self.0.len() - 1;
        let new = self.0[last];
        let open = self.open_sides();
        let hidden = |k: &usize| self.0[*k].kind == CellType::Armor && open[*k] < 2 && self.0[*k].touches(new);
        if let Some(k) = (0..last).find(hidden) {
            self.0[last].kind = CellType::Armor;
            self.0[k].kind = new.kind;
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
                    .filter(|s| in_range(s.q, s.r) && plan.at(s.q, s.r).is_none())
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
