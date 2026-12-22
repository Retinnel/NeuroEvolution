//! Мир и один шаг симуляции.
//!
//! Правило параллелизма: проходы, которым нужны соседи, читают `&cells` и возвращают
//! вектор результатов; изменения применяются отдельным проходом (параллельно, если меняется
//! только своя клетка, или последовательно, если затрагиваются две клетки).

use std::f32::consts::PI;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read};
use std::path::Path;

use glam::Vec2;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::cell::{Cell, CellRef, Synapse};
use crate::field::{compute_light, Field, LightSpot, Vent};
use crate::genome::*;
use crate::grid::Grid;
use crate::params::{missing_params_bytes, Params};
use crate::rng::{hash01, hash_signed, Rng};
use crate::stats::{Sample, Stats};
use crate::{sigmoid, wrap_delta};

pub const SAVE_VERSION: u32 = 9;
const BUCKET: f32 = 16.0;
const CONTACT_RANGE: f32 = 12.0;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GenomeSlot {
    pub g: Genome,
    pub refs: u32,
}

#[derive(Serialize, Deserialize)]
pub struct World {
    pub version: u32,
    pub params: Params,
    pub tick: u64,
    pub rng: Rng,
    pub cells: Vec<Cell>,
    free_cells: Vec<u32>,
    pub alive_count: usize,
    pub genomes: Vec<Option<GenomeSlot>>,
    free_genomes: Vec<u32>,
    next_genome_id: u64,
    pub nutrients: Field,
    pub light: Field,
    pub spots: Vec<LightSpot>,
    pub vents: Vec<Vent>,
    pub stats: Stats,
    #[serde(skip)]
    grid: Grid,
    /// Время по проходам (мс, сглаженное) — для профилирования.
    #[serde(skip)]
    pub timings: Timings,
    /// Компактный снимок клеток на начало тика (кэш-дружелюбный поиск соседей).
    #[serde(skip)]
    lite: Vec<Lite>,
}

#[derive(Clone, Copy, Default)]
struct Lite {
    pos: Vec2,
    rad: f32,
    genome: u32,
}

pub const PASS_NAMES: [&str; 9] =
    ["grid", "neural", "physics", "energy", "develop", "structural", "environment", "death", "components"];

#[derive(Default, Clone, Debug)]
pub struct Timings {
    pub ms: [f32; 9],
}

impl Timings {
    fn add(&mut self, k: usize, t: std::time::Instant) {
        let v = t.elapsed().as_secs_f32() * 1000.0;
        self.ms[k] = self.ms[k] * 0.98 + v * 0.02;
    }
}

#[derive(Default, Clone, Copy)]
struct PhysOut {
    vel: Vec2,
    out_dir: Vec2,
    bite: Option<(u32, f32)>,
    bond: Option<u32>,
}

#[derive(Default, Clone, Copy)]
struct EnergyFlow {
    ni: u32,
    got: f32,
    photo: f32,
    cost: f32,
    overflow: f32,
}

fn incoming_cap(kind: CellType, g: &Genome) -> usize {
    if kind == CellType::Neuron { g.max_synapses as usize } else { 8 }
}

fn absorb_rate(kind: CellType, p: &Params) -> f32 {
    if kind == CellType::Mouth { p.mouth_absorb_rate } else { p.absorb_rate }
}

impl World {
    pub fn new(params: Params, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let spots = (0..params.light_spots).map(|_| LightSpot::random(&mut rng, params.world_size)).collect();
        // Жерла стартуют с разным возрастом, чтобы не гасли все разом.
        let vents = (0..params.vents)
            .map(|_| {
                let mut v = Vent::random(&mut rng, params.world_size, params.vent_life);
                v.age = rng.below(v.life as usize) as u32;
                v
            })
            .collect();
        let nutrients = Field::new(params.world_size, params.field_res, params.nutrient_cap * 0.5);
        let light = Field::new(params.world_size, params.field_res, 0.0);
        let mut w = Self {
            version: SAVE_VERSION,
            params,
            tick: 0,
            rng,
            cells: Vec::new(),
            free_cells: Vec::new(),
            alive_count: 0,
            genomes: Vec::new(),
            free_genomes: Vec::new(),
            next_genome_id: 1,
            nutrients,
            light,
            spots,
            vents,
            stats: Stats::default(),
            grid: Grid::default(),
            timings: Timings::default(),
            lite: Vec::new(),
        };
        compute_light(&mut w.light, &w.spots, &w.params, 0);
        for _ in 0..w.params.initial_cells {
            w.spawn_random();
        }
        w.components();
        w
    }

    // ------------------------------------------------------------------ доступ

    pub fn genome(&self, gi: u32) -> &Genome {
        &self.genomes[gi as usize].as_ref().expect("dead genome").g
    }

    pub fn cell_ref(&self, idx: u32) -> CellRef {
        CellRef { idx, ver: self.cells[idx as usize].ver }
    }

    pub fn resolve(&self, r: CellRef) -> Option<&Cell> {
        self.cells.get(r.idx as usize).filter(|c| c.alive && c.ver == r.ver)
    }

    /// Все клетки организма (связной компоненты) с данным корнем.
    pub fn organism_members(&self, org: u32) -> Vec<u32> {
        self.cells
            .iter()
            .enumerate()
            .filter(|(_, c)| c.alive && c.organism == org)
            .map(|(i, _)| i as u32)
            .collect()
    }

    /// Вся энергия мира: живые клетки + питательные вещества.
    pub fn total_energy(&self) -> f64 {
        let cells: f64 = self.cells.iter().filter(|c| c.alive).map(|c| c.energy as f64).sum();
        let nutrients: f64 = self.nutrients.data.iter().map(|&v| v as f64).sum();
        cells + nutrients
    }

    pub fn nearest_cell(&self, p: Vec2, max_dist: f32) -> Option<u32> {
        let w = self.params.world_size;
        let mut best = None;
        let mut bd = max_dist * max_dist;
        for (i, c) in self.cells.iter().enumerate() {
            if !c.alive {
                continue;
            }
            let d = wrap_delta(c.pos - p, w).length_squared();
            if d < bd {
                bd = d;
                best = Some(i as u32);
            }
        }
        best
    }

    pub fn save(&self, path: impl AsRef<Path>) -> io::Result<()> {
        if let Some(dir) = path.as_ref().parent() {
            std::fs::create_dir_all(dir)?;
        }
        let f = BufWriter::new(File::create(path)?);
        bincode::serialize_into(f, self).map_err(io::Error::other)
    }

    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        let mut f = BufReader::new(File::open(path)?);
        let mut head = [0u8; 4];
        f.read_exact(&mut head)?;
        let version = u32::from_le_bytes(head);
        let missing = missing_params_bytes(version)
            .ok_or_else(|| io::Error::other(format!("save version {version} != {SAVE_VERSION}")))?;
        // Версии различаются только параметрами в конце `Params`. `Params` идёт сразу за версией
        // и имеет постоянную длину: читаем то, что есть, и дописываем умолчания недостающих.
        let defaults = bincode::serialize(&Params::default()).map_err(io::Error::other)?;
        let (old, new) = defaults.split_at(defaults.len() - missing);
        let mut params = vec![0u8; old.len()];
        f.read_exact(&mut params)?;
        let mut w: World =
            bincode::deserialize_from((&head[..]).chain(&params[..]).chain(new).chain(f)).map_err(io::Error::other)?;
        if version < 8 {
            // Затенение подобрано вместе с новыми светом и моторами, а у старого мира они свои:
            // он живёт по прежним законам, пока их не сбросят к умолчанию.
            w.params.shading = 1.0;
        }
        if version < 9 {
            w.params.retype_cost = 0.0;
            w.params.eat_crowding = 0.0;
            w.params.vent_spread = 0.0;
        }
        w.version = SAVE_VERSION;
        Ok(w)
    }

    // ------------------------------------------------------------------ рождение / смерть

    fn next_id(&mut self) -> u64 {
        self.next_genome_id += 1;
        self.next_genome_id
    }

    fn add_genome(&mut self, g: Genome) -> u32 {
        let slot = Some(GenomeSlot { g, refs: 0 });
        if let Some(i) = self.free_genomes.pop() {
            self.genomes[i as usize] = slot;
            i
        } else {
            self.genomes.push(slot);
            (self.genomes.len() - 1) as u32
        }
    }

    fn genome_dec(&mut self, gi: u32) {
        let slot = self.genomes[gi as usize].as_mut().expect("dec dead genome");
        slot.refs -= 1;
        if slot.refs == 0 {
            self.genomes[gi as usize] = None;
            self.free_genomes.push(gi);
        }
    }

    fn random_max_age(&mut self) -> u32 {
        let m = self.params.max_age as f32;
        (m * self.rng.range(0.7, 1.3)) as u32
    }

    fn alloc_cell(&mut self, mut cell: Cell) -> CellRef {
        cell.alive = true;
        cell.born_tick = self.tick;
        self.genomes[cell.genome as usize].as_mut().expect("alloc with dead genome").refs += 1;
        self.alive_count += 1;
        self.stats.births += 1;
        let idx = if let Some(i) = self.free_cells.pop() {
            cell.ver = self.cells[i as usize].ver.wrapping_add(1);
            self.cells[i as usize] = cell;
            i
        } else {
            cell.ver = 1;
            self.cells.push(cell);
            (self.cells.len() - 1) as u32
        };
        let c = &mut self.cells[idx as usize];
        if c.org_size == 0 {
            c.organism = idx;
            c.org_size = 1;
        }
        CellRef { idx, ver: c.ver }
    }

    pub fn spawn_random(&mut self) {
        let id = self.next_id();
        let g = Genome::random(&mut self.rng, id);
        let gi = self.add_genome(g);
        let w = self.params.world_size;
        let pos = Vec2::new(self.rng.range(0.0, w), self.rng.range(0.0, w));
        let dir = Vec2::from_angle(self.rng.range(0.0, 2.0 * PI));
        let kind = if self.rng.chance(0.6) { CellType::Photo } else { CellType::Stem };
        let max_age = self.random_max_age();
        self.stats.energy.spawn_in += 1.0;
        self.alloc_cell(Cell {
            genome: gi,
            pos,
            dir,
            out_dir: dir,
            kind,
            energy: 1.0,
            max_age,
            adhesion: 0.5,
            ..Default::default()
        });
    }

    fn kill_cell(&mut self, i: usize) {
        let body = self.params.body_value;
        let c = &mut self.cells[i];
        if !c.alive {
            return;
        }
        c.alive = false;
        let energy = c.energy.max(0.0) + body;
        // Тело возвращается в среду плюс `body_value` «из ничего»; отрицательный остаток энергии
        // клетки при этом списывается.
        self.stats.energy.death_in += (energy - c.energy) as f64;
        let pos = c.pos;
        let gi = c.genome;
        let bonds = std::mem::take(&mut c.bonds);
        c.syn.clear();
        c.org_size = 0;
        self.nutrients.add(pos, energy);
        for b in bonds {
            self.cells[b.idx as usize].bonds.retain(|x| x.idx != i as u32);
        }
        self.genome_dec(gi);
        self.free_cells.push(i as u32);
        self.alive_count -= 1;
        self.stats.deaths += 1;
    }

    fn unbond(&mut self, i: usize, j: usize) {
        self.cells[i].bonds.retain(|b| b.idx != j as u32);
        self.cells[j].bonds.retain(|b| b.idx != i as u32);
    }

    /// Связь между клетками одного генома + синапсы в обе стороны.
    fn try_bond(&mut self, i: usize, j: usize) {
        let max_bonds = self.params.max_bonds;
        let (ci, cj) = (&self.cells[i], &self.cells[j]);
        if !ci.alive || !cj.alive || ci.genome != cj.genome || i == j {
            return;
        }
        if ci.bonds.len() >= max_bonds || cj.bonds.len() >= max_bonds || ci.is_bonded_to(CellRef { idx: j as u32, ver: 0 }) {
            return;
        }
        let ri = CellRef { idx: i as u32, ver: ci.ver };
        let rj = CellRef { idx: j as u32, ver: cj.ver };
        let (ki, kj) = (ci.kind, cj.kind);
        let g = self.genome(ci.genome);
        let w_ij = g.syn_init[ki as usize][kj as usize];
        let w_ji = g.syn_init[kj as usize][ki as usize];
        let cap_i = incoming_cap(ki, g);
        let cap_j = incoming_cap(kj, g);
        let tick = self.tick;
        self.cells[i].bonds.push(rj);
        self.cells[j].bonds.push(ri);
        if self.cells[j].syn.len() < cap_j && !self.cells[j].has_input_from(i as u32) {
            self.cells[j].syn.push(Synapse { pre: ri, w: w_ij, born: tick, idle: 0 });
        }
        if self.cells[i].syn.len() < cap_i && !self.cells[i].has_input_from(j as u32) {
            self.cells[i].syn.push(Synapse { pre: rj, w: w_ji, born: tick, idle: 0 });
        }
    }

    /// Клетка сменила тип: её связи с соседями получают веса из генома для новой пары типов
    /// (исчезнувшие синапсы создаются заново). Дочь рождается с типом матери, поэтому без этого
    /// ген «сенсор → мотор» почти не действовал: вес оставался от пары одинаковых клеток.
    fn rewire(&mut self, i: usize) {
        let bonds: Vec<usize> = self.cells[i].bonds.iter().map(|b| b.idx as usize).collect();
        for j in bonds {
            self.set_innate_synapse(i, j);
            self.set_innate_synapse(j, i);
        }
    }

    fn set_innate_synapse(&mut self, pre: usize, post: usize) {
        let (kp, kq) = (self.cells[pre].kind, self.cells[post].kind);
        let g = self.genome(self.cells[post].genome);
        let w = g.syn_init[kp as usize][kq as usize];
        let cap = incoming_cap(kq, g);
        let r = self.cell_ref(pre as u32);
        let tick = self.tick;
        let c = &mut self.cells[post];
        if let Some(s) = c.syn.iter_mut().find(|s| s.pre == r) {
            s.w = w;
            s.idle = 0;
        } else if c.syn.len() < cap {
            c.syn.push(Synapse { pre: r, w, born: tick, idle: 0 });
        }
    }

    fn divide(&mut self, i: usize) {
        let world = self.params.world_size;
        let divide_cost = self.params.divide_cost;
        let c = &self.cells[i];
        // Внутренней клетке со всеми занятыми связями дочь не к чему прикрепить: без этой проверки
        // она рождалась несвязанным клоном (размножение без мутации в обход спор) прямо в толще ткани.
        if c.want_spore <= 0.5 && c.bonds.len() >= self.params.max_bonds {
            return;
        }
        let dirv = Vec2::from_angle(c.div_angle).rotate(c.out_dir);
        let r = c.radius();
        let e_child = (c.energy - divide_cost) * 0.5;
        if e_child <= 0.05 {
            return;
        }
        let spore = c.want_spore > 0.5;
        if spore {
            let donors = self.spore_donors(i);
            if donors.len() > 1 {
                self.release_cluster(&donors, dirv);
                return;
            }
        }
        let c = &self.cells[i];
        let (pos, kind, gi, memory, morpho, adhesion, organism, org_size) =
            (c.pos, c.kind, c.genome, c.memory, c.morpho, c.adhesion, c.organism, c.org_size);
        let max_age = self.random_max_age();
        {
            let m = &mut self.cells[i];
            m.energy = e_child;
            m.last_division = m.age;
        }
        self.stats.energy.divide_out += divide_cost as f64;
        if spore {
            let id = self.next_id();
            let g = self.genomes[gi as usize].as_ref().unwrap().g.mutated(&mut self.rng, id);
            let ngi = self.add_genome(g);
            self.stats.spores += 1;
            self.alloc_cell(Cell {
                genome: ngi,
                pos: (pos + dirv * r * 2.4).rem_euclid(Vec2::splat(world)),
                vel: dirv * 1.5,
                dir: dirv,
                out_dir: dirv,
                kind: CellType::Stem,
                energy: e_child,
                max_age,
                adhesion: 0.5,
                ..Default::default()
            });
        } else {
            let child = self.alloc_cell(Cell {
                genome: gi,
                pos: (pos + dirv * r * 0.9).rem_euclid(Vec2::splat(world)),
                dir: dirv,
                out_dir: dirv,
                kind,
                energy: e_child,
                max_age,
                adhesion,
                memory,
                morpho,
                organism,
                org_size: org_size + 1,
                ..Default::default()
            });
            let m = &mut self.cells[i];
            m.pos = (m.pos - dirv * r * 0.3).rem_euclid(Vec2::splat(world));
            self.try_bond(i, child.idx as usize);
        }
    }

    /// Клетки, которые войдут в спору матери `i` (она первая). Размер задаёт её адгезия, то есть
    /// геном: липкая мать отпускает комочек до `spore_size` клеток, рыхлая — одиночку.
    /// Комочек растёт по связям, поэтому связен; сначала берутся типы, которых в нём ещё нет, —
    /// так сенсор и мотор попадают к потомству вместе.
    pub(crate) fn spore_donors(&self, i: usize) -> Vec<usize> {
        let p = &self.params;
        let max = ((1.0 + self.cells[i].adhesion * p.spore_size as f32) as usize).min(p.spore_size as usize);
        let mut donors = vec![i];
        while donors.len() < max {
            let mut next = None;
            for b in donors.iter().flat_map(|&d| &self.cells[d].bonds) {
                let j = b.idx as usize;
                // Донор платит за дочь столько же, сколько при делении: голодный не участвует.
                if donors.contains(&j) || self.cells[j].energy < p.divide_energy * 0.5 {
                    continue;
                }
                let new_type = donors.iter().all(|&d| self.cells[d].kind != self.cells[j].kind);
                if new_type || next.is_none() {
                    next = Some(j);
                }
                if new_type {
                    break;
                }
            }
            match next {
                Some(j) => donors.push(j),
                None => break,
            }
        }
        donors
    }

    /// Спора из нескольких клеток: каждый донор делится, дочери повторяют расположение, типы и связи
    /// доноров и вместе уходят с одним мутировавшим геномом.
    fn release_cluster(&mut self, donors: &[usize], dirv: Vec2) {
        let world = self.params.world_size;
        let divide_cost = self.params.divide_cost;
        let mature_age = self.params.differentiation_age;
        if donors.iter().any(|&d| (self.cells[d].energy - divide_cost) * 0.5 <= 0.05) {
            return;
        }
        let mother = donors[0];
        let origin = self.cells[mother].pos;
        let rel: Vec<Vec2> = donors.iter().map(|&d| wrap_delta(self.cells[d].pos - origin, world)).collect();
        // Сдвиг, при котором даже самая задняя дочь оказывается впереди матери.
        let back = rel.iter().map(|r| -r.dot(dirv)).fold(0.0, f32::max);
        let shift = dirv * (back + self.cells[mother].radius() * 2.4);

        let id = self.next_id();
        let g = self.genomes[self.cells[mother].genome as usize].as_ref().unwrap().g.mutated(&mut self.rng, id);
        let genome = self.add_genome(g);
        self.stats.spores += 1;
        let mut children = Vec::with_capacity(donors.len());
        for (&d, r) in donors.iter().zip(&rel) {
            let max_age = self.random_max_age();
            let m = &mut self.cells[d];
            m.energy = (m.energy - divide_cost) * 0.5;
            m.last_division = m.age;
            // Дочь зрелой клетки рождается зрелой: иначе она заново выбирает тип и сенсор с мотором теряются.
            let age = m.age.min(mature_age);
            let child = Cell {
                genome,
                age,
                last_division: age,
                pos: (origin + *r + shift).rem_euclid(Vec2::splat(world)),
                vel: dirv * 1.5,
                dir: m.dir,
                out_dir: m.out_dir,
                kind: m.kind,
                energy: m.energy,
                max_age,
                adhesion: m.adhesion,
                memory: m.memory,
                morpho: m.morpho,
                ..Default::default()
            };
            self.stats.energy.divide_out += divide_cost as f64;
            children.push(self.alloc_cell(child).idx as usize);
        }
        let organism = *children.iter().min().unwrap() as u32;
        for (a, &ca) in children.iter().enumerate() {
            self.cells[ca].organism = organism;
            self.cells[ca].org_size = children.len() as u32;
            for b in a + 1..children.len() {
                if self.cells[donors[a]].bonds.iter().any(|x| x.idx as usize == donors[b]) {
                    self.try_bond(ca, children[b]);
                }
            }
        }
    }

    // ------------------------------------------------------------------ шаг

    pub fn step(&mut self) {
        self.tick += 1;
        let p = self.params.clone();
        if self.tick % 10 == 0 {
            compute_light(&mut self.light, &self.spots, &p, self.tick);
        }
        use std::time::Instant;
        let t = Instant::now();
        self.grid.build(&self.cells, p.world_size, BUCKET);
        self.lite.clear();
        self.lite.extend(self.cells.iter().map(|c| Lite {
            pos: c.pos,
            rad: if c.alive { c.radius() } else { 0.0 },
            genome: if c.alive { c.genome } else { u32::MAX },
        }));
        self.timings.add(0, t);
        let t = Instant::now();
        self.neural_pass(&p);
        self.timings.add(1, t);
        let t = Instant::now();
        self.physics_pass(&p);
        self.timings.add(2, t);
        let t = Instant::now();
        self.energy_pass(&p);
        self.timings.add(3, t);
        let t = Instant::now();
        if self.tick % p.grn_interval == 0 {
            self.development_pass(&p);
        }
        self.timings.add(4, t);
        let t = Instant::now();
        if self.tick % p.struct_interval == 0 {
            self.structural_pass(&p);
        }
        self.timings.add(5, t);
        let t = Instant::now();
        self.environment_pass(&p);
        self.timings.add(6, t);
        let t = Instant::now();
        self.death_pass();
        self.timings.add(7, t);
        let t = Instant::now();
        if self.tick % 10 == 0 {
            self.components();
        }
        self.timings.add(8, t);
        while self.alive_count < p.min_cells {
            self.spawn_random();
        }
        if self.tick % (50 * self.stats.stride) == 0 {
            self.record_stats();
        }
    }

    /// Стимулы сенсора: [градиент света, градиент еды, чужие клетки впереди, касание чужих].
    fn sense(&self, c: &Cell, p: &Params) -> [f32; SENSE_CH] {
        let d = c.out_dir;
        let h = 12.0;
        let s0 = (self.light.sample(c.pos + d * h) - self.light.sample(c.pos - d * h)) * 6.0;
        let s1 = (self.nutrients.sample(c.pos + d * h) - self.nutrients.sample(c.pos - d * h)) * 6.0;
        let mut ahead: f32 = 0.0;
        let mut touch: f32 = 0.0;
        let r = p.sensor_range;
        let rc = c.radius();
        self.grid.for_each_near(c.pos, r, |j| {
            let o = self.lite[j as usize];
            if o.genome == c.genome {
                return;
            }
            let v = wrap_delta(o.pos - c.pos, p.world_size);
            let dist = v.length();
            if dist < r && dist > 0.01 {
                let al = v.dot(d) / dist;
                if al > 0.3 {
                    ahead += (1.0 - dist / r) * al;
                }
                if dist < rc + o.rad + 1.0 {
                    touch += 1.0;
                }
            }
        });
        [s0, s1, (ahead * 0.5).min(2.0), touch.min(2.0)]
    }

    fn neural_pass(&mut self, p: &Params) {
        let acts: Vec<f32> = self.cells.iter().map(|c| c.act).collect();
        let vers: Vec<u32> = self.cells.iter().map(|c| if c.alive { c.ver } else { u32::MAX }).collect();
        let stims: Vec<[f32; SENSE_CH]> = (0..self.cells.len())
            .into_par_iter()
            .map(|i| {
                let c = &self.cells[i];
                if c.alive && c.kind == CellType::Sensor { self.sense(c, p) } else { [0.0; SENSE_CH] }
            })
            .collect();
        let World { cells, genomes, .. } = self;
        let genomes = &*genomes;
        cells.par_iter_mut().enumerate().for_each(|(i, c)| {
            if !c.alive {
                return;
            }
            let g = &genomes[c.genome as usize].as_ref().unwrap().g;
            c.syn.retain(|s| vers[s.pre.idx as usize] == s.pre.ver);
            let mut input = 0.0;
            for s in &c.syn {
                input += s.w * acts[s.pre.idx as usize];
            }
            let bias = g.bias[c.kind as usize];
            let target = match c.kind {
                CellType::Sensor => {
                    let st = stims[i];
                    let mut s = 0.0;
                    for k in 0..SENSE_CH {
                        s += g.sensor_tuning[k] * st[k];
                    }
                    c.stim = s;
                    (s + 0.5 * input + bias).tanh()
                }
                // Долго возбуждённый нейрон устаёт, долго заторможенный — отдыхает и легче включается.
                CellType::Neuron => (input + bias - p.fatigue * c.mean).tanh(),
                // Мотор тоже устаёт: тяга держится, только если сигнал меняется.
                CellType::Motor => (input + bias - p.motor_fatigue * c.mean).tanh(),
                CellType::Mouth => (input + bias).tanh(),
                _ => (0.5 * input + bias).tanh() * 0.5,
            };
            c.act += c.kind.neural_tau() * (target - c.act);
            let post = c.act;
            let pl = g.plasticity;
            if pl[P_ETA] > 0.0 {
                for s in c.syn.iter_mut() {
                    let pre = acts[s.pre.idx as usize];
                    let dw = pl[0] * (pl[1] * pre * post + pl[2] * pre + pl[3] * post + pl[4]);
                    s.w = (s.w + dw).clamp(-4.0, 4.0);
                }
            }
            // Входы делят общий бюджет: усилился один — ослабли остальные. Без этого Хебб загонял
            // все веса в предел, и нейроны, возбуждая друг друга, залипали на максимуме.
            let total: f32 = c.syn.iter().map(|s| s.w.abs()).sum();
            if total > p.syn_budget {
                let k = p.syn_budget / total;
                for s in c.syn.iter_mut() {
                    s.w *= k;
                }
            }
            c.trace += 0.1 * (post - c.trace);
            c.mean += 0.005 * (post - c.mean);
        });
    }

    fn physics_pass(&mut self, p: &Params) {
        let w = p.world_size;
        let tick = self.tick;
        let outs: Vec<PhysOut> = {
            let cells = &self.cells;
            let grid = &self.grid;
            let lite = &self.lite;
            (0..cells.len())
                .into_par_iter()
                .map(|i| {
                    let c = &cells[i];
                    if !c.alive {
                        return PhysOut::default();
                    }
                    let ri = c.radius();
                    let mut f = Vec2::ZERO;
                    let mut bite = None;
                    let mut best_e = -1.0;
                    let mut bond = None;
                    let bite_strength =
                        if c.kind == CellType::Mouth { p.bite * sigmoid(4.0 * c.act) } else { 0.0 };
                    grid.for_each_near(c.pos, CONTACT_RANGE, |j| {
                        if j as usize == i {
                            return;
                        }
                        let l = lite[j as usize];
                        let d = wrap_delta(l.pos - c.pos, w);
                        let rr = ri + l.rad;
                        let d2 = d.length_squared();
                        if d2 >= rr * rr {
                            return;
                        }
                        let o = &cells[j as usize];
                        let (n, dist) = if d2 < 1e-6 {
                            (Vec2::from_angle(hash01(tick, i as u64) * 2.0 * PI), 0.0)
                        } else {
                            let dist = d2.sqrt();
                            (d / dist, dist)
                        };
                        f -= n * (rr - dist) * p.repulsion;
                        if o.genome != c.genome {
                            if bite_strength > 0.01 && o.energy > best_e {
                                best_e = o.energy;
                                bite = Some((j, bite_strength));
                            }
                        } else if bond.is_none()
                            && (j as usize) > i
                            && c.adhesion > 0.5
                            && o.adhesion > 0.5
                            && c.bonds.len() < p.max_bonds
                            && o.bonds.len() < p.max_bonds
                            && !c.bonds.iter().any(|b| b.idx == j)
                        {
                            bond = Some(j);
                        }
                    });
                    let mut centroid = Vec2::ZERO;
                    for b in &c.bonds {
                        let o = &cells[b.idx as usize];
                        let d = wrap_delta(o.pos - c.pos, w);
                        let dist = d.length().max(1e-3);
                        let rest = ri + o.radius();
                        f += d / dist * (dist - rest) * p.bond_stiffness;
                        centroid += d;
                    }
                    let out_dir = if c.bonds.is_empty() {
                        c.dir
                    } else {
                        let m = -centroid / c.bonds.len() as f32;
                        if m.length_squared() > 1.0 { m.normalize() } else { c.out_dir }
                    };
                    if c.kind == CellType::Motor {
                        f -= out_dir * c.act * p.motor_force;
                    }
                    f += Vec2::new(hash_signed(tick, 2 * i as u64), hash_signed(tick, 2 * i as u64 + 1)) * p.brownian;
                    let mut vel = c.vel * p.inertia + f * p.mobility;
                    let sp = vel.length();
                    if sp > p.max_speed {
                        vel *= p.max_speed / sp;
                    }
                    PhysOut { vel, out_dir, bite, bond }
                })
                .collect()
        };
        self.cells.par_iter_mut().zip(outs.par_iter()).for_each(|(c, o)| {
            if !c.alive {
                return;
            }
            c.vel = o.vel;
            c.pos = (c.pos + o.vel).rem_euclid(Vec2::splat(w));
            c.out_dir = o.out_dir;
        });
        for (i, o) in outs.iter().enumerate() {
            if let Some((j, amount)) = o.bite {
                self.apply_bite(i, j as usize, amount, p);
            }
            if let Some(j) = o.bond {
                self.try_bond(i, j as usize);
            }
        }
        // Разрыв перерастянутых связей.
        let mut breaks = Vec::new();
        for (i, c) in self.cells.iter().enumerate() {
            if !c.alive {
                continue;
            }
            for b in &c.bonds {
                if (b.idx as usize) > i {
                    let o = &self.cells[b.idx as usize];
                    let d = wrap_delta(o.pos - c.pos, w).length();
                    if d > (c.radius() + o.radius()) * p.bond_break_stretch {
                        breaks.push((i, b.idx as usize));
                    }
                }
            }
        }
        for (i, j) in breaks {
            self.unbond(i, j);
        }
    }

    fn apply_bite(&mut self, i: usize, j: usize, amount: f32, p: &Params) {
        if !self.cells[i].alive || !self.cells[j].alive {
            return;
        }
        let mut amt = amount;
        if self.cells[j].kind == CellType::Armor {
            amt *= 1.0 - p.armor_protection;
        }
        // Крупный организм труднее прокусить: одиночка получает укус целиком,
        // организм из 10 клеток (при size_protection = 1) — втрое слабее, из 100 — в 5.6 раза.
        let size = self.cells[j].org_size.max(1) as f32;
        amt /= 1.0 + p.size_protection * size.ln();
        amt = amt.min(self.cells[j].energy.max(0.0));
        if amt <= 0.0 {
            return;
        }
        self.cells[j].energy -= amt;
        let pos = self.cells[j].pos;
        let m = &mut self.cells[i];
        let gained = amt * p.bite_efficiency;
        // Сверх `max_energy` рот не удержит: излишек проливается в среду вместе с потерями укуса.
        let kept = gained.min((p.max_energy - m.energy).max(0.0));
        m.energy += kept;
        m.last_bite_tick = self.tick;
        self.nutrients.add(pos, amt - kept);
    }

    fn energy_pass(&mut self, p: &Params) {
        let ln = self.light.n;
        let nn = self.nutrients.n;
        let mut photo = vec![0u16; ln * ln];
        // Суммарный «аппетит» клеток в каждой ячейке питательных веществ: если клеток много,
        // ячейка делится между ними пропорционально, а не уходит в минус.
        let mut demand = vec![0f32; nn * nn];
        for c in &self.cells {
            if !c.alive {
                continue;
            }
            if c.kind == CellType::Photo {
                photo[self.light.index(c.pos)] += 1;
            }
            demand[self.nutrients.index(c.pos)] += absorb_rate(c.kind, p);
        }
        // Параллельно: доход/расход; поглощение из сетки считается по снимку и вычитается потом.
        let flows: Vec<EnergyFlow> = {
            let World { cells, light, nutrients, .. } = self;
            let (light, nutrients) = (&*light, &*nutrients);
            cells
                .par_iter_mut()
                .map(|c| {
                    if !c.alive {
                        return EnergyFlow { ni: u32::MAX, ..Default::default() };
                    }
                    // Клетка в ткани теряет меньше энергии: экономия растёт с числом связей.
                    let embedded = (c.bonds.len() as f32 / p.max_bonds.max(1) as f32).min(1.0);
                    let base = p.base_cost * (1.0 - p.tissue_saving * embedded);
                    let mut cost = base + p.type_cost[c.kind as usize] + p.synapse_cost * c.syn.len() as f32;
                    if c.kind == CellType::Motor {
                        cost += p.motor_act_cost * c.act.abs();
                    }
                    if c.kind == CellType::Mouth {
                        cost += p.bite_cost * sigmoid(4.0 * c.act);
                    }
                    let mut photo_gain = 0.0;
                    if c.kind == CellType::Photo {
                        let n = photo[light.index(c.pos)].max(1) as f32;
                        let share = (p.light_cap_per_cell / n).min(1.0).powf(p.shading);
                        photo_gain = light.sample(c.pos) * p.light_gain * share;
                    }
                    let ni = nutrients.index(c.pos);
                    let share = absorb_rate(c.kind, p) / demand[ni].max(1.0);
                    let eaters = demand[ni] / p.mouth_absorb_rate.max(1e-6);
                    let crowding = (1.5 / eaters).min(1.0).powf(p.eat_crowding);
                    let got = nutrients.data[ni].max(0.0) * share * crowding;
                    let raw = c.energy + photo_gain + got - cost;
                    c.energy = raw.min(p.max_energy);
                    c.age += 1;
                    EnergyFlow { ni: ni as u32, got, photo: photo_gain, cost, overflow: raw - c.energy }
                })
                .collect()
        };
        let led = &mut self.stats.energy;
        for f in flows {
            if f.ni != u32::MAX {
                self.nutrients.data[f.ni as usize] -= f.got;
                led.photo_in += f.photo as f64;
                led.metabolism_out += f.cost as f64;
                led.overflow_out += f.overflow as f64;
            }
        }
        // Перетекание энергии по связям (консервативно).
        let energies: Vec<f32> = self.cells.iter().map(|c| c.energy).collect();
        let k = p.share_rate * 0.5;
        self.cells.par_iter_mut().for_each(|c| {
            if !c.alive || c.bonds.is_empty() {
                return;
            }
            let mut d = 0.0;
            for b in &c.bonds {
                d += energies[b.idx as usize] - c.energy;
            }
            c.energy += d * k;
        });
    }

    fn development_pass(&mut self, p: &Params) {
        let tick = self.tick;
        let morphos: Vec<[f32; MORPHO]> = self.cells.iter().map(|c| c.morpho).collect();
        let outs: Vec<[f32; GRN_OUT]> = (0..self.cells.len())
            .into_par_iter()
            .map(|i| {
                let c = &self.cells[i];
                let mut out = [0.0; GRN_OUT];
                if !c.alive {
                    return out;
                }
                let g = self.genome(c.genome);
                let mut inp = [0.0; GRN_IN];
                inp[0] = 1.0;
                inp[1] = c.energy / p.max_energy;
                inp[2] = (c.age as f32 / 1000.0).min(2.0);
                inp[3] = c.bonds.len() as f32 / 6.0;
                if !c.bonds.is_empty() {
                    for b in &c.bonds {
                        for k in 0..MORPHO {
                            inp[4 + k] += morphos[b.idx as usize][k];
                        }
                    }
                    for k in 0..MORPHO {
                        inp[4 + k] /= c.bonds.len() as f32;
                    }
                }
                inp[8..8 + MEMORY].copy_from_slice(&c.memory);
                inp[11] = self.light.sample(c.pos);
                inp[12] = self.nutrients.sample(c.pos);
                inp[13] = (c.org_size as f32 + 1.0).ln() / 256f32.ln();
                inp[14] = c.act;
                inp[15] = hash_signed(tick, i as u64) * 0.5;
                g.grn(&inp, &mut out);
                out
            })
            .collect();
        let World { cells, genomes, .. } = self;
        let genomes = &*genomes;
        let old_kinds: Vec<CellType> = cells.iter().map(|c| c.kind).collect();
        cells.par_iter_mut().zip(outs.par_iter()).for_each(|(c, o)| {
            if !c.alive {
                return;
            }
            for k in 0..MORPHO {
                c.morpho[k] = o[O_MORPHO + k].tanh();
            }
            for k in 0..MEMORY {
                c.memory[k] = o[O_MEMORY + k].tanh();
            }
            c.adhesion = sigmoid(o[O_ADHESION]);
            c.want_divide = sigmoid(o[O_DIVIDE]);
            c.want_spore = sigmoid(o[O_SPORE]);
            c.div_angle = o[O_ANGLE].tanh() * PI;
            if c.age < p.differentiation_age {
                let logits = &o[O_TYPE..O_TYPE + NUM_TYPES];
                let (best, bv) = logits
                    .iter()
                    .enumerate()
                    .fold((0, f32::MIN), |acc, (k, &v)| if v > acc.1 { (k, v) } else { acc });
                // Переучиваться может только клетка, которой есть чем заплатить (см. `retype_cost`).
                let affordable = c.kind == CellType::Stem || c.energy > p.retype_cost;
                if best != c.kind as usize && bv > logits[c.kind as usize] + 0.3 && affordable {
                    c.kind = CellType::from_index(best);
                    // Нейрон, ставший другим типом, мог набрать входов больше лимита нового типа:
                    // оставляем самые сильные.
                    let cap = incoming_cap(c.kind, &genomes[c.genome as usize].as_ref().unwrap().g);
                    if c.syn.len() > cap {
                        c.syn.sort_by(|a, b| b.w.abs().total_cmp(&a.w.abs()));
                        c.syn.truncate(cap);
                    }
                }
            }
        });
        for (i, &old) in old_kinds.iter().enumerate() {
            if self.cells[i].alive && self.cells[i].kind != old {
                if old != CellType::Stem {
                    let pos = self.cells[i].pos;
                    self.cells[i].energy -= p.retype_cost;
                    self.nutrients.add(pos, p.retype_cost);
                }
                self.rewire(i);
            }
        }
        // Отсоединение при низкой адгезии: не сразу и не бесплатно. Раньше это был дармовой способ
        // размножаться одиночками, и на длинных прогонах он вытеснял многоклеточных.
        for i in 0..self.cells.len() {
            let c = &self.cells[i];
            if c.alive
                && c.adhesion < 0.2
                && !c.bonds.is_empty()
                && c.energy > p.detach_cost
                && hash01(tick ^ 0x5bd1_e995, i as u64) < p.detach_chance
            {
                let pos = c.pos;
                self.cells[i].energy -= p.detach_cost;
                self.nutrients.add(pos, p.detach_cost);
                let c = &self.cells[i];
                let bonds: Vec<usize> = c.bonds.iter().map(|b| b.idx as usize).collect();
                for j in bonds {
                    self.unbond(i, j);
                }
            }
        }
        // Деление.
        let ready = |c: &Cell| {
            c.alive
                && c.want_divide > 0.5
                && c.energy > p.divide_energy
                && c.age.saturating_sub(c.last_division) >= p.divide_cooldown
        };
        let candidates: Vec<usize> = self.cells.iter().enumerate().filter(|(_, c)| ready(c)).map(|(i, _)| i).collect();
        for i in candidates {
            if self.alive_count >= p.max_cells {
                break;
            }
            // Клетка могла только что отдать дочь в спору соседа.
            if ready(&self.cells[i]) {
                self.divide(i);
            }
        }
    }

    /// Структурная пластичность: рост синапсов по совместным колебаниям активности и обрезка слабых.
    fn structural_pass(&mut self, p: &Params) {
        let tick = self.tick;
        let w = p.world_size;
        // 1. Обрезка (каждая клетка правит только свои входящие).
        let vers: Vec<u32> = self.cells.iter().map(|c| if c.alive { c.ver } else { u32::MAX }).collect();
        let orgs: Vec<u32> = self.cells.iter().map(|c| c.organism).collect();
        let pos: Vec<Vec2> = self.cells.iter().map(|c| c.pos).collect();
        let pruned: u64 = {
            let World { cells, genomes, .. } = self;
            let genomes = &*genomes;
            cells
                .par_iter_mut()
                .map(|c| {
                    if !c.alive {
                        return 0u64;
                    }
                    let g = &genomes[c.genome as usize].as_ref().unwrap().g;
                    let before = c.syn.len();
                    let (org, cpos) = (c.organism, c.pos);
                    let max_d = g.axon_range * 1.5 + 12.0;
                    c.syn.retain_mut(|s| {
                        let j = s.pre.idx as usize;
                        if vers[j] != s.pre.ver || orgs[j] != org {
                            return false;
                        }
                        if wrap_delta(pos[j] - cpos, w).length() > max_d {
                            return false;
                        }
                        if s.w.abs() < g.prune_threshold {
                            s.idle += 1;
                        } else {
                            s.idle = 0;
                        }
                        s.idle < 6
                    });
                    let removed = (before - c.syn.len()) as u64;
                    if removed > 0 {
                        c.last_prune_tick = tick;
                    }
                    removed
                })
                .sum()
        };
        self.stats.syn_pruned += pruned;

        // 2. Рост: нейрон ищет в радиусе аксона клетку своего организма с наибольшей совместной
        //    флуктуацией активности и связывается с ней.
        let proposals: Vec<(u32, u32, f32)> = (0..self.cells.len())
            .into_par_iter()
            .flat_map_iter(|i| {
                let mut out: Vec<(u32, u32, f32)> = Vec::new();
                let c = &self.cells[i];
                if !c.alive || c.kind != CellType::Neuron || c.energy < 0.3 {
                    return out;
                }
                let g = self.genome(c.genome);
                let fi = c.trace - c.mean;
                let mut best: Option<(u32, f32)> = None;
                let r = g.axon_range;
                self.grid.for_each_near(c.pos, r, |j| {
                    if j as usize == i {
                        return;
                    }
                    let o = &self.cells[j as usize];
                    if !o.alive || o.organism != c.organism || o.genome != c.genome {
                        return;
                    }
                    if wrap_delta(o.pos - c.pos, w).length() > r {
                        return;
                    }
                    if c.has_input_from(j) && o.has_input_from(i as u32) {
                        return;
                    }
                    let co = fi * (o.trace - o.mean);
                    if best.is_none_or(|(_, b)| co.abs() > b.abs()) {
                        best = Some((j, co));
                    }
                });
                if let Some((j, co)) = best {
                    // Порог в генах задан для «колебаний» ~0.1, отсюда масштаб.
                    if co.abs() * 100.0 > g.grow_threshold {
                        let wsign = co.signum() * 0.5;
                        if c.syn.len() < incoming_cap(c.kind, g) && !c.has_input_from(j) {
                            out.push((j, i as u32, wsign));
                        }
                        let o = &self.cells[j as usize];
                        if matches!(o.kind, CellType::Motor | CellType::Mouth | CellType::Neuron)
                            && o.syn.len() < incoming_cap(o.kind, g)
                            && !o.has_input_from(i as u32)
                        {
                            out.push((i as u32, j, wsign));
                        }
                    }
                }
                out
            })
            .collect();
        for (pre, post, wv) in proposals {
            let (pre, post) = (pre as usize, post as usize);
            if !self.cells[pre].alive || !self.cells[post].alive {
                continue;
            }
            let cap = incoming_cap(self.cells[post].kind, self.genome(self.cells[post].genome));
            let pc = &self.cells[post];
            if pc.syn.len() >= cap || pc.has_input_from(pre as u32) {
                continue;
            }
            let r = self.cell_ref(pre as u32);
            self.cells[post].syn.push(Synapse { pre: r, w: wv, born: tick, idle: 0 });
            self.stats.syn_grown += 1;
        }
    }

    fn environment_pass(&mut self, p: &Params) {
        let led = &mut self.stats.energy;
        if p.nutrient_decay > 0.0 {
            let mut decayed = 0.0f64;
            for v in self.nutrients.data.iter_mut() {
                let d = *v * p.nutrient_decay;
                *v -= d;
                decayed += d as f64;
            }
            led.decay_out += decayed;
        }
        let mut regen = 0u64;
        for v in self.nutrients.data.iter_mut() {
            if *v < p.nutrient_cap {
                *v += p.nutrient_regen;
                regen += 1;
            }
        }
        led.regen_in += regen as f64 * p.nutrient_regen as f64;
        self.vents_pass(p);
        if self.tick % 5 == 0 {
            self.nutrients.diffuse(p.nutrient_diffusion);
        }
    }

    /// Жерла: стареют, выдают пищу пятном 3×3 ячейки, погасшие появляются в новом месте.
    /// Число жерл следует за `params.vents` (его можно менять на лету).
    fn vents_pass(&mut self, p: &Params) {
        let w = p.world_size;
        self.vents.truncate(p.vents);
        while self.vents.len() < p.vents {
            let v = Vent::random(&mut self.rng, w, p.vent_life);
            self.vents.push(v);
        }
        let cell = self.nutrients.cell;
        let mut emitted = 0.0f64;
        for k in 0..self.vents.len() {
            let v = &mut self.vents[k];
            v.age += 1;
            if v.age >= v.life {
                *v = Vent::random(&mut self.rng, w, p.vent_life);
            }
            v.pos = (v.pos + v.velocity(k, p.vent_speed)).rem_euclid(Vec2::splat(w));
            let v = &self.vents[k];
            let total = p.vent_rate * v.strength();
            if total <= 0.0 {
                continue;
            }
            let pos = v.pos;
            let r = p.vent_spread / cell;
            if r > 1.5 {
                let n = r.ceil() as i32;
                let weight = |dx: i32, dy: i32| (1.0 - (dx * dx + dy * dy) as f32 / (r * r)).max(0.0);
                let spots = || (-n..=n).flat_map(|dy| (-n..=n).map(move |dx| (dx, dy)));
                let sum: f32 = spots().map(|(dx, dy)| weight(dx, dy)).sum();
                for (dx, dy) in spots() {
                    let q = (pos + Vec2::new(dx as f32, dy as f32) * cell).rem_euclid(Vec2::splat(w));
                    self.nutrients.add(q, total * weight(dx, dy) / sum);
                }
                emitted += total as f64;
                continue;
            }
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let share = match dx.abs() + dy.abs() {
                        0 => 0.4,
                        1 => 0.1,
                        _ => 0.05,
                    };
                    let q = (pos + Vec2::new(dx as f32, dy as f32) * cell).rem_euclid(Vec2::splat(w));
                    self.nutrients.add(q, total * share);
                }
            }
            emitted += total as f64;
        }
        self.stats.energy.vent_in += emitted;
    }

    fn death_pass(&mut self) {
        let dead: Vec<usize> = self
            .cells
            .iter()
            .enumerate()
            .filter(|(_, c)| c.alive && (c.energy <= 0.0 || c.age > c.max_age))
            .map(|(i, _)| i)
            .collect();
        for i in dead {
            self.kill_cell(i);
        }
    }

    /// Union-find по связям: корень компоненты = минимальный индекс клетки.
    pub fn components(&mut self) {
        let n = self.cells.len();
        let mut parent: Vec<u32> = (0..n as u32).collect();
        fn find(parent: &mut [u32], mut x: u32) -> u32 {
            while parent[x as usize] != x {
                let up = parent[parent[x as usize] as usize];
                parent[x as usize] = up;
                x = up;
            }
            x
        }
        for i in 0..n {
            if !self.cells[i].alive {
                continue;
            }
            for b in &self.cells[i].bonds {
                let a = find(&mut parent, i as u32);
                let c = find(&mut parent, b.idx);
                if a != c {
                    let (lo, hi) = if a < c { (a, c) } else { (c, a) };
                    parent[hi as usize] = lo;
                }
            }
        }
        let mut size = vec![0u32; n];
        let mut roots = vec![0u32; n];
        for i in 0..n {
            if self.cells[i].alive {
                let r = find(&mut parent, i as u32);
                roots[i] = r;
                size[r as usize] += 1;
            }
        }
        for (i, c) in self.cells.iter_mut().enumerate() {
            if c.alive {
                c.organism = roots[i];
                c.org_size = size[roots[i] as usize];
            }
        }
        self.mutate_fragments(&roots, &size);
    }

    /// Распад организма — тоже размножение: крупнейший фрагмент сохраняет геном, остальные
    /// получают мутировавшую копию, как спора. Без этого линия, размножающаяся только распадом,
    /// захватывала мир и эволюция останавливалась (среднее поколение застывало на нуле).
    /// Заодно организм всегда остаётся связной компонентой с собственным геномом.
    fn mutate_fragments(&mut self, roots: &[u32], size: &[u32]) {
        let n = self.cells.len();
        // Крупнейший фрагмент каждого генома (при равенстве — с меньшим корнем).
        let mut keeper: Vec<(u32, u32)> = vec![(u32::MAX, 0); self.genomes.len()];
        for i in 0..n {
            let c = &self.cells[i];
            if !c.alive || roots[i] as usize != i {
                continue;
            }
            let k = &mut keeper[c.genome as usize];
            if size[i] > k.1 {
                *k = (i as u32, size[i]);
            }
        }
        let mut remap = vec![u32::MAX; n];
        let mut any = false;
        for i in 0..n {
            let c = &self.cells[i];
            if !c.alive || roots[i] as usize != i || keeper[c.genome as usize].0 == i as u32 {
                continue;
            }
            let gi = c.genome;
            let id = self.next_id();
            let g = self.genomes[gi as usize].as_ref().expect("live genome").g.mutated(&mut self.rng, id);
            remap[i] = self.add_genome(g);
            self.stats.fragments += 1;
            any = true;
        }
        if !any {
            return;
        }
        for i in 0..n {
            if !self.cells[i].alive {
                continue;
            }
            let ng = remap[roots[i] as usize];
            if ng == u32::MAX {
                continue;
            }
            let old = self.cells[i].genome;
            self.cells[i].genome = ng;
            self.genomes[ng as usize].as_mut().expect("new genome").refs += 1;
            self.genome_dec(old);
        }
    }

    fn record_stats(&mut self) {
        let mut s = Sample { tick: self.tick, cells: self.alive_count as u32, ..Default::default() };
        let mut multi_cells = 0u64;
        let mut neural_in_multi = 0u64;
        for c in &self.cells {
            if !c.alive {
                continue;
            }
            s.types[c.kind as usize] += 1;
            s.synapses += c.syn.len() as u32;
            if c.org_size >= 2 {
                multi_cells += 1;
                if matches!(c.kind, CellType::Neuron | CellType::Sensor | CellType::Motor) {
                    neural_in_multi += 1;
                }
            }
            s.max_size = s.max_size.max(c.org_size);
        }
        for (i, c) in self.cells.iter().enumerate() {
            if c.alive && c.organism as usize == i {
                s.organisms += 1;
                if c.org_size >= 2 {
                    s.multicell += 1;
                }
            }
        }
        s.mean_multi_size = if s.multicell > 0 { multi_cells as f32 / s.multicell as f32 } else { 0.0 };
        s.neural_fraction = if multi_cells > 0 { neural_in_multi as f32 / multi_cells as f32 } else { 0.0 };
        let mut gen_sum = 0u64;
        for g in self.genomes.iter().flatten() {
            s.genomes += 1;
            s.max_generation = s.max_generation.max(g.g.generation);
            gen_sum += g.g.generation as u64;
        }
        s.mean_generation = if s.genomes > 0 { gen_sum as f32 / s.genomes as f32 } else { 0.0 };
        self.arc_stats(&mut s);
        s.energy_cells = self.cells.iter().filter(|c| c.alive).map(|c| c.energy).sum();
        s.energy_total = self.total_energy() as f32;
        self.stats.push(s);
    }

    fn arc_stats(&self, s: &mut Sample) {
        let n = self.cells.len();
        let arcs = crate::analysis::arcs(self, crate::analysis::ARC_MIN_W);
        // Флаги по корню организма: 1 — есть дуга, 2 — есть дуга через нейрон.
        let mut flags = vec![0u8; n];
        let mut fluct = 0.0f64;
        let mut fluct_n = 0u32;
        for i in 0..n {
            let c = &self.cells[i];
            if !c.alive {
                continue;
            }
            if arcs.effector_reached(self, i) {
                flags[c.organism as usize] |= 1;
                if c.kind == CellType::Motor {
                    fluct += (c.trace - c.mean).abs() as f64;
                    fluct_n += 1;
                }
            }
            if arcs.effector_via_neuron(self, i) {
                flags[c.organism as usize] |= 2;
            }
        }
        let mut neurons = vec![0u32; n];
        for c in self.cells.iter().filter(|c| c.alive && c.kind == CellType::Neuron) {
            neurons[c.organism as usize] += 1;
        }
        for (i, c) in self.cells.iter().enumerate() {
            if !c.alive || c.organism as usize != i {
                continue;
            }
            let f = flags[i];
            if f & 1 != 0 {
                s.arc_orgs += 1;
            }
            if f & 2 != 0 {
                s.arc_neuron_orgs += 1;
                s.arc_max_size = s.arc_max_size.max(c.org_size);
                s.arc_max_neurons = s.arc_max_neurons.max(neurons[i]);
            }
        }
        s.arc_motor_fluct = if fluct_n > 0 { (fluct / fluct_n as f64) as f32 } else { 0.0 };
    }
}
