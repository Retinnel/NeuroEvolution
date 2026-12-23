//! Мир и один шаг симуляции.
//!
//! Правило параллелизма: проходы, которым нужны соседи, читают `&cells` и возвращают
//! вектор результатов; изменения применяются отдельным проходом (параллельно, если меняется
//! только своя клетка, или последовательно, если затрагиваются две клетки).

use std::collections::HashMap;
use std::f32::consts::PI;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use glam::Vec2;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::brain::{Brain, EYE_CH};
use crate::cell::{Cell, CellRef, Synapse};
use crate::field::{compute_light, Chunk, Field, LightSpot, Vent};
use crate::genome::*;
use crate::grid::Grid;
use crate::params::{missing_params_bytes, Params};
use crate::plan::{Plan, Slot, NO_SLOT, SPACING};
use crate::rng::{hash01, hash_signed, Rng};
use crate::stats::{Sample, Stats};
use crate::walls::Walls;
use crate::{sigmoid, wrap_delta};

pub const SAVE_VERSION: u32 = 14;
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
    /// Стены. В сейве лежат после мира, вместе с чертежами и мозгами.
    #[serde(skip)]
    pub walls: Walls,
    /// Куски еды из жерл. В сейве лежат последними.
    #[serde(skip)]
    pub chunks: Vec<Chunk>,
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

/// Тело с чертежом как целое: где середина, куда повёрнуто и как его толкают моторы.
#[derive(Default, Clone, Copy)]
struct Frame {
    n: f32,
    /// Положение первой клетки тела; остальное отсчитано от неё (мир замкнут).
    anchor: Vec2,
    middle: Vec2,
    heading: Vec2,
    /// Момент инерции относительно середины.
    inertia: f32,
    push: Vec2,
    spin: f32,
    /// Общая скорость тела.
    drift: Vec2,
}

impl Frame {
    /// Сила, с которой общая тяга действует на клетку тела в точке `pos`.
    fn thrust_at(&self, pos: Vec2, world: f32) -> Vec2 {
        let arm = wrap_delta(pos - self.anchor, world) - self.middle;
        self.push / self.n + arm.perp() * self.spin / self.inertia
    }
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
            walls: Walls::default(),
            chunks: Vec::new(),
            grid: Grid::default(),
            timings: Timings::default(),
            lite: Vec::new(),
        };
        w.walls.update(&w.params, &mut w.rng);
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

    /// Вся энергия мира: живые клетки + питательные вещества + куски еды.
    pub fn total_energy(&self) -> f64 {
        let cells: f64 = self.cells.iter().filter(|c| c.alive).map(|c| c.energy as f64).sum();
        let nutrients: f64 = self.nutrients.data.iter().map(|&v| v as f64).sum();
        let chunks: f64 = self.chunks.iter().map(|c| c.food as f64).sum();
        cells + nutrients + chunks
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
        let mut f = BufWriter::new(File::create(path)?);
        // Чертежи тел и места клеток идут следом за миром (с версии 10).
        let plans: Vec<Plan> =
            self.genomes.iter().map(|g| g.as_ref().map_or_else(Plan::default, |g| g.g.plan.clone())).collect();
        let slots: Vec<u16> = self.cells.iter().map(|c| c.slot).collect();
        bincode::serialize_into(&mut f, self).map_err(io::Error::other)?;
        bincode::serialize_into(&mut f, &(plans, slots)).map_err(io::Error::other)?;
        // Мозги и стены — с версии 13.
        let brains: Vec<Brain> =
            self.genomes.iter().map(|g| g.as_ref().map_or_else(Brain::default, |g| g.g.brain.clone())).collect();
        bincode::serialize_into(&mut f, &(brains, &self.walls)).map_err(io::Error::other)?;
        // Куски еды — с версии 14.
        bincode::serialize_into(&mut f, &self.chunks).map_err(io::Error::other)?;
        f.flush()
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
        let mut w: World = bincode::deserialize_from((&head[..]).chain(&params[..]).chain(new).chain(&mut f))
            .map_err(io::Error::other)?;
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
        if version < 14 {
            w.params.chunk_food = 0.0;
            w.params.armor_skin = 0.0;
        }
        if version < 13 {
            w.params.wall_density = 0.0;
            w.params.brain_wires = 0;
            w.params.body_thrust = 0.0;
        }
        if version < 12 {
            w.params.streamline = 0.0;
        }
        if version < 11 {
            w.params.scent_range = 0.0;
            w.params.motor_wobble = 0.0;
            w.params.blood_flow = 0.0;
        }
        if version < 10 {
            w.params.youth = 0;
            w.params.kin_tolerance = 0.0;
            w.params.armor_shield = 0.0;
            w.params.body_plan = 0;
            w.params.size_advantage = 0.0;
            w.params.size_saving = 0.0;
            for c in &mut w.cells {
                c.slot = NO_SLOT;
            }
        } else {
            let (plans, slots): (Vec<Plan>, Vec<u16>) = bincode::deserialize_from(&mut f).map_err(io::Error::other)?;
            for (g, plan) in w.genomes.iter_mut().zip(plans) {
                if let Some(g) = g {
                    g.g.plan = plan;
                }
            }
            for (c, slot) in w.cells.iter_mut().zip(slots) {
                c.slot = slot;
            }
        }
        if version >= 13 {
            let (brains, walls): (Vec<Brain>, Walls) = bincode::deserialize_from(&mut f).map_err(io::Error::other)?;
            for (g, brain) in w.genomes.iter_mut().zip(brains) {
                if let Some(g) = g {
                    g.g.brain = brain;
                }
            }
            w.walls = walls;
            w.walls.update(&w.params, &mut w.rng);
        }
        if version >= 14 {
            w.chunks = bincode::deserialize_from(&mut f).map_err(io::Error::other)?;
        }
        w.version = SAVE_VERSION;
        Ok(w)
    }

    // ------------------------------------------------------------------ рождение / смерть

    fn next_id(&mut self) -> u64 {
        self.next_genome_id += 1;
        self.next_genome_id
    }

    fn add_genome(&mut self, mut g: Genome) -> u32 {
        if self.params.brain_wires > 0 && !g.brain.fits(&g.plan) {
            g.brain = Brain::from_genome(&g);
        }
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
        let mut g = Genome::random(&mut self.rng, id);
        if self.params.body_plan > 0 {
            let skin = self.params.armor_skin > 0.0;
            g.plan = Plan::random(&mut self.rng, self.params.body_plan as usize, skin);
            if self.params.brain_wires > 0 && self.params.body_plan >= 5 && self.rng.chance(0.25) {
                (g.plan, g.brain) = Brain::helmsman();
                for _ in 0..self.rng.below(5) {
                    let old = g.plan.clone();
                    g.plan.mutate(&mut self.rng, self.params.body_plan as usize, skin);
                    g.brain.follow(&old, &g.plan, &mut self.rng);
                    g.brain.mutate(&g.plan, &mut self.rng, self.params.brain_wires as usize);
                }
            } else if self.params.brain_wires > 0 {
                g.brain = Brain::from_genome(&g);
                // Стены предки видят каждый по-своему: что с этим делать, решит отбор.
                let fear = self.rng.normal();
                g.brain.nodes.iter_mut().for_each(|n| n.sense[EYE_CH - 1] = fear);
            }
        }
        let planned = g.plan.0.first().map(|s| s.kind);
        let gi = self.add_genome(g);
        let w = self.params.world_size;
        let mut pos = Vec2::new(self.rng.range(0.0, w), self.rng.range(0.0, w));
        for _ in 0..10 {
            if self.walls.distance(pos) > 10.0 {
                break;
            }
            pos = Vec2::new(self.rng.range(0.0, w), self.rng.range(0.0, w));
        }
        let dir = Vec2::from_angle(self.rng.range(0.0, 2.0 * PI));
        let any = if self.rng.chance(0.6) { CellType::Photo } else { CellType::Stem };
        let kind = planned.unwrap_or(any);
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
        // Связи по чертежу мозга ставит `wire_up`.
        let innate = self.brain_of(&self.cells[i]).is_some();
        self.cells[i].bonds.push(rj);
        self.cells[j].bonds.push(ri);
        if innate {
            return;
        }
        // Синапс мог остаться от прежней связи этих клеток, а тип с тех пор сменился: вес берётся заново.
        self.set_innate_synapse(i, j);
        self.set_innate_synapse(j, i);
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
            let mut g = self.genomes[gi as usize].as_ref().unwrap().g.mutated(&mut self.rng, id);
            g.plan = Plan::default();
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
                slot: NO_SLOT,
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
        if donors.iter().any(|&d| !self.can_pass(self.cells[d].pos, self.cells[d].pos + shift)) {
            return;
        }

        let id = self.next_id();
        let mut g = self.genomes[self.cells[mother].genome as usize].as_ref().unwrap().g.mutated(&mut self.rng, id);
        g.plan = Plan::default();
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

    // ------------------------------------------------------------------ тело по чертежу

    /// Растёт ли клетка по чертежу.
    fn is_planned(&self, c: &Cell) -> bool {
        self.params.body_plan > 0 && c.slot != NO_SLOT && !self.genome(c.genome).plan.0.is_empty()
    }

    /// Врождённый мозг клетки: он есть у тел с чертежом, если включён закон `brain_wires`.
    pub fn brain_of(&self, c: &Cell) -> Option<&Brain> {
        let brain = &self.genome(c.genome).brain;
        (self.params.brain_wires > 0 && (c.slot as usize) < brain.nodes.len()).then_some(brain)
    }

    /// Протянуть врождённые связи к клетке места `k` и от неё. `body` — кто занимает места тела
    /// (`u32::MAX` — место пусто).
    fn wire_up(&mut self, k: usize, body: &[u32]) {
        let tick = self.tick;
        let Some(brain) = self.brain_of(&self.cells[body[k] as usize]) else { return };
        let at = |k: u16| body.get(k as usize).copied().filter(|&i| i != u32::MAX);
        let links: Vec<(u32, u32, f32)> = brain
            .wires
            .iter()
            .filter(|x| x.from as usize == k || x.to as usize == k)
            .filter_map(|x| Some((at(x.from)?, at(x.to)?, x.w)))
            .collect();
        for (pre, post, w) in links {
            let pre = self.cell_ref(pre);
            let syn = &mut self.cells[post as usize].syn;
            syn.retain(|s| s.pre.idx != pre.idx);
            syn.push(Synapse { pre, w, born: tick, idle: 0 });
        }
    }

    /// Геномам без чертежа (мир начат по прежним законам) он снимается с живого тела.
    fn adopt_plans(&mut self) {
        let max = self.params.body_plan as usize;
        let world = self.params.world_size;
        for i in 0..self.cells.len() {
            if self.cells[i].alive && self.genome(self.cells[i].genome).plan.0.is_empty() {
                self.cells[i].slot = NO_SLOT;
            }
        }
        for root in 0..self.cells.len() {
            let c = &self.cells[root];
            if !c.alive || !self.genome(c.genome).plan.0.is_empty() {
                continue;
            }
            let gi = c.genome;
            let (plan, body) = Plan::from_body(root, c.kind, max, |i| {
                let ci = &self.cells[i];
                let near = |b: &CellRef| {
                    let o = &self.cells[b.idx as usize];
                    (b.idx as usize, o.kind, wrap_delta(o.pos - ci.pos, world))
                };
                ci.bonds.iter().map(near).collect()
            });
            for (k, &i) in body.iter().enumerate() {
                self.cells[i].slot = k as u16;
            }
            self.genomes[gi as usize].as_mut().expect("live genome").g.plan = plan;
        }
    }

    /// Поворот тела относительно чертежа, оценённый по соседям клетки `i`.
    fn heading(&self, i: usize) -> Vec2 {
        let c = &self.cells[i];
        let plan = &self.genome(c.genome).plan.0;
        let mut sum = Vec2::ZERO;
        for b in &c.bonds {
            let o = &self.cells[b.idx as usize];
            if o.slot != NO_SLOT {
                let want = plan[o.slot as usize].pos() - plan[c.slot as usize].pos();
                let have = wrap_delta(o.pos - c.pos, self.params.world_size);
                sum += Vec2::new(want.dot(have), want.perp_dot(have));
            }
        }
        sum.try_normalize().unwrap_or(c.dir)
    }

    /// Рост и размножение тел с чертежом. Пока в теле есть пустые места, клетки заполняют их
    /// (так же зарастают раны), а взрослое, полное тело отпускает споры.
    fn grow_bodies(&mut self, ready: &[usize]) {
        // Кто занимает места каждого тела; ключ — геном: один геном — один организм.
        let mut bodies: HashMap<u32, Vec<u32>> = HashMap::new();
        for &i in ready {
            let gi = self.cells[i].genome;
            bodies.entry(gi).or_insert_with(|| vec![u32::MAX; self.genome(gi).plan.0.len()]);
        }
        for (i, c) in self.cells.iter().enumerate() {
            if c.alive && c.slot != NO_SLOT {
                if let Some(b) = bodies.get_mut(&c.genome) {
                    b[c.slot as usize] = i as u32;
                }
            }
        }
        for &i in ready {
            if self.alive_count >= self.params.max_cells {
                break;
            }
            if !self.can_divide(&self.cells[i]) {
                continue;
            }
            let body = bodies.get_mut(&self.cells[i].genome).expect("collected above");
            let plan = &self.genome(self.cells[i].genome).plan.0;
            let here = plan[self.cells[i].slot as usize];
            let empty = |k: &usize| body[*k] == u32::MAX;
            if let Some(k) = (0..plan.len()).filter(empty).find(|&k| plan[k].touches(here)) {
                if let Some(child) = self.grow_slot(i, k, body) {
                    body[k] = child;
                    self.wire_up(k, body);
                }
            } else if !(0..plan.len()).any(|k| empty(&k)) {
                let members: Vec<usize> = body.iter().map(|&m| m as usize).collect();
                self.release_spore(i, &members);
            }
        }
    }

    /// Клетка `i` делится, дочь занимает место `k` и связывается со всеми соседями по чертежу.
    fn grow_slot(&mut self, i: usize, k: usize, body: &[u32]) -> Option<u32> {
        let world = self.params.world_size;
        let e_child = (self.cells[i].energy - self.params.divide_cost) * 0.5;
        if e_child <= 0.05 {
            return None;
        }
        let max_age = self.random_max_age();
        let heading = self.heading(i);
        let c = &self.cells[i];
        let plan = &self.genome(c.genome).plan.0;
        let slot = plan[k];
        let dirv = heading.rotate(slot.pos() - plan[c.slot as usize].pos()).normalize();
        let near: Vec<usize> = (0..plan.len())
            .filter(|&n| body[n] != u32::MAX && plan[n].touches(slot))
            .map(|n| body[n] as usize)
            .collect();
        let child = Cell {
            genome: c.genome,
            pos: (c.pos + dirv * c.radius() * 1.6).rem_euclid(Vec2::splat(world)),
            vel: c.vel,
            dir: heading,
            out_dir: dirv,
            kind: slot.kind,
            energy: e_child,
            max_age,
            adhesion: 1.0,
            memory: c.memory,
            morpho: c.morpho,
            organism: c.organism,
            org_size: c.org_size + 1,
            slot: k as u16,
            ..Default::default()
        };
        let m = &mut self.cells[i];
        m.energy = e_child;
        m.last_division = m.age;
        self.stats.energy.divide_out += self.params.divide_cost as f64;
        let child = self.alloc_cell(child).idx;
        self.try_bond(i, child as usize);
        for j in near {
            let gap = wrap_delta(self.cells[j].pos - self.cells[child as usize].pos, world).length();
            if gap < SPACING * 2.0 {
                self.try_bond(j, child as usize);
            }
        }
        Some(child)
    }

    /// Можно ли попасть из `from` в `to` по прямой, не задев камня, и поместится ли там клетка.
    fn can_pass(&self, from: Vec2, to: Vec2) -> bool {
        if self.walls.is_empty() {
            return true;
        }
        let way = to - from;
        let steps = (way.length() / 6.0).ceil().max(1.0) as i32;
        self.walls.distance(to) > 6.0
            && (1..steps).all(|k| self.walls.distance(from + way * (k as f32 / steps as f32)) > 2.0)
    }

    /// Взрослое тело `members` отпускает спору: первые места чертежа с мутировавшим геномом.
    /// Каждую клетку споры оплачивает одна из самых сытых клеток тела, как при обычном делении.
    fn release_spore(&mut self, i: usize, members: &[usize]) {
        let p = self.params.clone();
        let mut donors = members.to_vec();
        donors.sort_by(|&a, &b| self.cells[b].energy.total_cmp(&self.cells[a].energy).then(a.cmp(&b)));
        let seed_size = (members.len() as f32 * p.birth_share).ceil() as usize;
        donors.truncate(seed_size.max(1));
        let need = (p.divide_energy * 0.5).max(p.divide_cost + 0.1);
        if donors.iter().any(|&d| self.cells[d].energy < need) {
            return;
        }
        let id = self.next_id();
        let parent = self.cells[i].genome as usize;
        let mut g = self.genomes[parent].as_ref().expect("live genome").g.mutated(&mut self.rng, id);
        if self.rng.chance(p.plan_mutation) {
            let old = g.plan.clone();
            g.plan.mutate(&mut self.rng, p.body_plan as usize, p.armor_skin > 0.0);
            if p.brain_wires == 0 {
                g.brain = Brain::default();
            } else if g.brain.fits(&old) {
                g.brain.follow(&old, &g.plan, &mut self.rng);
            }
        }
        if p.brain_wires > 0 && g.brain.fits(&g.plan) && self.rng.chance(p.brain_mutation) {
            g.brain.mutate(&g.plan, &mut self.rng, p.brain_wires as usize);
        }
        donors.truncate(g.plan.0.len());
        let seed: Vec<Slot> = g.plan.0[..donors.len()].to_vec();

        let world = p.world_size;
        let c = &self.cells[i];
        let (origin, out) = (c.pos, c.out_dir.try_normalize().unwrap_or(c.dir));
        let heading = Vec2::from_angle(c.div_angle).rotate(self.heading(i));
        let rel: Vec<Vec2> = seed.iter().map(|s| heading.rotate(s.pos())).collect();
        // Спора появляется снаружи: за самой дальней клеткой тела в эту сторону. Если там камень, тело
        // пробует другие стороны: раньше часть детёныша рождалась в стене или за ней и погибала.
        let spot = [0.0, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 4.0].into_iter().find_map(|k: f32| {
            let dirv = Vec2::from_angle(k * PI / 4.0).rotate(out);
            let front =
                members.iter().map(|&m| wrap_delta(self.cells[m].pos - origin, world).dot(dirv)).fold(0.0, f32::max);
            let back = rel.iter().map(|r| -r.dot(dirv)).fold(0.0, f32::max);
            let base = origin + dirv * (front + back + SPACING * 1.2);
            rel.iter().all(|r| self.can_pass(origin, base + *r)).then_some((dirv, base))
        });
        let Some((dirv, base)) = spot else {
            // Вокруг один камень: клетка отдохнёт и попробует позже.
            self.cells[i].last_division = self.cells[i].age;
            return;
        };
        let genome = self.add_genome(g);
        self.stats.spores += 1;

        let mut children = Vec::with_capacity(seed.len());
        for (k, &d) in donors.iter().enumerate() {
            let max_age = self.random_max_age();
            let m = &mut self.cells[d];
            m.energy = (m.energy - p.divide_cost) * 0.5;
            m.last_division = m.age;
            let energy = m.energy;
            self.stats.energy.divide_out += p.divide_cost as f64;
            let child = Cell {
                genome,
                pos: (base + rel[k]).rem_euclid(Vec2::splat(world)),
                vel: dirv * 1.5,
                dir: heading,
                out_dir: rel[k].try_normalize().unwrap_or(dirv),
                kind: seed[k].kind,
                energy,
                max_age,
                adhesion: 1.0,
                slot: k as u16,
                ..Default::default()
            };
            children.push(self.alloc_cell(child).idx as usize);
        }
        let organism = *children.iter().min().expect("at least one cell") as u32;
        for (a, &ca) in children.iter().enumerate() {
            self.cells[ca].organism = organism;
            self.cells[ca].org_size = children.len() as u32;
            for b in a + 1..children.len() {
                if seed[a].touches(seed[b]) {
                    self.try_bond(ca, children[b]);
                }
            }
        }
        let body: Vec<u32> = children.iter().map(|&c| c as u32).collect();
        for k in 0..body.len() {
            self.wire_up(k, &body);
        }
    }

    // ------------------------------------------------------------------ шаг

    pub fn step(&mut self) {
        self.tick += 1;
        let p = self.params.clone();
        self.walls.update(&p, &mut self.rng);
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

    /// Стимулы сенсора: [градиент света, градиент еды, чужие клетки впереди, касание чужих, стена впереди].
    fn sense(&self, c: &Cell, smells: &[(Vec2, f32)], p: &Params) -> [f32; EYE_CH] {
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
        let wall = 1.5 * self.walls.ahead(c.pos, d.try_normalize().unwrap_or(c.dir), p.wall_sight);
        [s0, s1 + self.scent(c.pos, d, smells, p), (ahead * 0.5).min(2.0), touch.min(2.0), wall]
    }

    /// Запах еды вдоль направления `d`: от −1.5 (тянет сзади) до 1.5 (тянет спереди). Важна доля запаха
    /// с каждой стороны, а не его сила, поэтому далёкая еда чуется так же ясно, пока запах вообще есть.
    fn scent(&self, pos: Vec2, d: Vec2, smells: &[(Vec2, f32)], p: &Params) -> f32 {
        let (mut total, mut along) = (0.0f32, 0.0f32);
        // Кусков на карте сотни: дальние, от которых запаха меньше 5%, не в счёт.
        let reach = if p.chunk_food > 0.0 { (3.0 * p.scent_range).powi(2) } else { f32::MAX };
        for &(source, smell) in smells {
            let to = wrap_delta(source - pos, p.world_size);
            let r = to.length_squared();
            if r > reach {
                continue;
            }
            let r = r.sqrt();
            let s = smell * (-r / p.scent_range).exp();
            total += s;
            // У самой еды направление на него уже не важно: сигнал плавно гаснет.
            along += s * to.dot(d) / (r + 30.0);
        }
        1.5 * along / (total + 0.05)
    }

    /// Что и где пахнет: куски еды по их размеру, а без кусков — жерла, по средней несъеденной пище в круге.
    /// Пусто, если запаха нет.
    fn food_smells(&self, p: &Params) -> Vec<(Vec2, f32)> {
        if p.scent_range <= 0.0 {
            return Vec::new();
        }
        if p.chunk_food > 0.0 {
            return self.chunks.iter().map(|c| (c.pos, c.food / p.chunk_food)).collect();
        }
        let cell = self.nutrients.cell;
        let n = (p.vent_spread / cell).ceil().max(1.0) as i32;
        let smell = |v: &Vent| {
            let (mut sum, mut count) = (0.0, 0.0);
            for (dx, dy) in (-n..=n).flat_map(|dy| (-n..=n).map(move |dx| (dx, dy))) {
                if dx * dx + dy * dy <= n * n {
                    sum += self.nutrients.at(v.pos + Vec2::new(dx as f32, dy as f32) * cell);
                    count += 1.0;
                }
            }
            (v.pos, sum / count)
        };
        self.vents.iter().map(smell).collect()
    }

    fn neural_pass(&mut self, p: &Params) {
        let smells = self.food_smells(p);
        let acts: Vec<f32> = self.cells.iter().map(|c| c.act).collect();
        let vers: Vec<u32> = self.cells.iter().map(|c| if c.alive { c.ver } else { u32::MAX }).collect();
        let stims: Vec<[f32; EYE_CH]> = (0..self.cells.len())
            .into_par_iter()
            .map(|i| {
                let c = &self.cells[i];
                if c.alive && c.kind == CellType::Sensor { self.sense(c, &smells, p) } else { [0.0; EYE_CH] }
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
            let node = if p.brain_wires > 0 { g.brain.nodes.get(c.slot as usize) } else { None };
            let bias = node.map_or(g.bias[c.kind as usize], |n| n.bias);
            let target = match c.kind {
                CellType::Sensor => {
                    let st = stims[i];
                    let mut s = 0.0;
                    let tuning = node.map_or(&g.sensor_tuning[..], |n| &n.sense[..]);
                    for (a, b) in tuning.iter().zip(&st) {
                        s += a * b;
                    }
                    c.stim = s;
                    (s + 0.5 * input + bias).tanh()
                }
                // Долго возбуждённый нейрон устаёт, долго заторможенный — отдыхает и легче включается.
                // Врождённому мозгу усталость не нужна: она стирала бы память, а залипнуть ему не даёт отбор.
                CellType::Neuron if node.is_some() => (input + bias).tanh(),
                CellType::Neuron => (input + bias - p.fatigue * c.mean).tanh(),
                // Мотор тоже устаёт: тяга держится, только если сигнал меняется.
                CellType::Motor => (input + bias - p.motor_fatigue * c.mean).tanh(),
                CellType::Mouth => (input + bias).tanh(),
                _ => (0.5 * input + bias).tanh() * 0.5,
            };
            c.act += node.map_or(c.kind.neural_tau(), |n| n.rate) * (target - c.act);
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

    /// Ход, который тело сохраняет за тик сверх обычного для клетки (`streamline`); номер — организм.
    /// Общая скорость тела гаснет в `размер^streamline` раз медленнее, а внутренние колебания как раньше.
    fn body_drift(&self, p: &Params) -> Vec<Vec2> {
        if p.streamline <= 0.0 {
            return Vec::new();
        }
        let mut body = vec![(Vec2::ZERO, 0f32); self.cells.len()];
        for c in self.cells.iter().filter(|c| c.alive) {
            let b = &mut body[c.organism as usize];
            *b = (b.0 + c.vel, b.1 + 1.0);
        }
        let kept = |n: f32| (1.0 - p.inertia) * (1.0 - n.powf(-p.streamline));
        body.into_iter().map(|(sum, n)| if n > 1.0 { sum / n * kept(n) } else { Vec2::ZERO }).collect()
    }

    /// Куда мотор толкает: прочь от `out`, на слабой тяге рыская.
    fn motor_push(&self, i: usize, out: Vec2, p: &Params) -> Vec2 {
        let act = self.cells[i].act;
        let aim = p.motor_wobble * (1.0 - act.abs()) * hash_signed(self.tick / 60, i as u64);
        -Vec2::from_angle(aim).rotate(out) * act * p.motor_force
    }

    /// Тела с чертежами целиком (`body_thrust`); номер — геном: один геном — один организм.
    fn frames(&self, p: &Params) -> Vec<Frame> {
        if p.body_thrust <= 0.0 || p.body_plan == 0 {
            return Vec::new();
        }
        let w = p.world_size;
        // Суммы по клеткам: место в чертеже, место в теле и их произведения — из них поворот тела.
        #[derive(Default, Clone, Copy)]
        struct Sums {
            want: Vec2,
            turn: Vec2,
            square: f32,
        }
        let mut sums = vec![Sums::default(); self.genomes.len()];
        let mut frames = vec![Frame::default(); self.genomes.len()];
        for c in self.cells.iter().filter(|c| self.has_slot(c)) {
            let (f, s) = (&mut frames[c.genome as usize], &mut sums[c.genome as usize]);
            if f.n == 0.0 {
                f.anchor = c.pos;
                f.heading = c.dir;
            }
            let want = self.genome(c.genome).plan.0[c.slot as usize].pos();
            let have = wrap_delta(c.pos - f.anchor, w);
            f.n += 1.0;
            f.middle += have;
            f.drift += c.vel;
            s.want += want;
            s.turn += Vec2::new(want.dot(have), want.perp_dot(have));
            s.square += have.length_squared();
        }
        for (f, s) in frames.iter_mut().zip(&sums).filter(|(f, _)| f.n > 0.0) {
            let have = f.middle;
            f.middle /= f.n;
            f.drift /= f.n;
            let turn = s.turn - Vec2::new(s.want.dot(have), s.want.perp_dot(have)) / f.n;
            f.heading = turn.try_normalize().unwrap_or(f.heading);
            // Клетка — не точка: собственный размер не даёт маленькому телу крутиться волчком.
            f.inertia = s.square - have.length_squared() / f.n + f.n * 25.0;
        }
        for (i, c) in self.cells.iter().enumerate() {
            if c.kind != CellType::Motor || !self.has_slot(c) {
                continue;
            }
            let f = &mut frames[c.genome as usize];
            let out = self.genome(c.genome).plan.outward(c.slot as usize);
            let out = out.map_or(c.out_dir, |o| f.heading.rotate(o));
            let push = self.motor_push(i, out, p) * p.body_thrust.min(1.0);
            f.push += push;
            f.spin += (wrap_delta(c.pos - f.anchor, w) - f.middle).perp_dot(push);
        }
        // Предел скорости тела чуть ниже, чем у клетки: иначе на полном ходу все клетки упирались бы в свой
        // предел, вращение срезалось, и быстрое тело не слушалось руля.
        let top = 0.8 * p.max_speed;
        for f in frames.iter_mut().filter(|f| f.push != Vec2::ZERO) {
            let kept = p.inertia + (1.0 - p.inertia) * (1.0 - f.n.powf(-p.streamline));
            let next = f.drift * kept + f.push / f.n * p.mobility;
            f.push += (next.clamp_length_max(top) - next) * f.n / p.mobility.max(1e-3);
        }
        frames
    }

    /// Жива ли клетка и есть ли у неё место в чертеже.
    fn has_slot(&self, c: &Cell) -> bool {
        c.alive && c.slot != NO_SLOT && (c.slot as usize) < self.genome(c.genome).plan.0.len()
    }

    fn physics_pass(&mut self, p: &Params) {
        let w = p.world_size;
        let tick = self.tick;
        let outs: Vec<PhysOut> = {
            let cells = &self.cells;
            let grid = &self.grid;
            let lite = &self.lite;
            let drift = self.body_drift(p);
            let walls = &self.walls;
            let frames = self.frames(p);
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
                    let mut plate = None;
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
                            if o.kind == CellType::Armor && p.armor_skin > 0.0 {
                                // Из нескольких плит — ближайшая.
                                let far = plate.is_some_and(|(_, d)| d < dist);
                                plate = if far { plate } else { Some((j, dist)) };
                            }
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
                            && self.may_stick(c, o)
                        {
                            bond = Some(j);
                        }
                    });
                    // Зубы упираются в плиту: пока рот её касается, до мягких клеток того же тела он не достаёт.
                    if let (Some((j, amount)), Some((k, _))) = (bite, plate) {
                        if cells[j as usize].genome == cells[k as usize].genome {
                            bite = Some((k, amount));
                        }
                    }
                    let mut centroid = Vec2::ZERO;
                    for b in &c.bonds {
                        let o = &cells[b.idx as usize];
                        let d = wrap_delta(o.pos - c.pos, w);
                        let dist = d.length().max(1e-3);
                        let rest = ri + o.radius();
                        f += d / dist * (dist - rest) * p.bond_stiffness;
                        centroid += d;
                    }
                    let steers = matches!(c.kind, CellType::Motor | CellType::Sensor) && self.is_planned(c);
                    let planned = if steers { self.genome(c.genome).plan.outward(c.slot as usize) } else { None };
                    let frame = if self.has_slot(c) { frames.get(c.genome as usize) } else { None };
                    let out_dir = if c.bonds.is_empty() {
                        c.dir
                    } else if let Some(out) = planned {
                        // Руль и взгляд задаёт чертёж: иначе у недоросшего или раненого тела они перекашиваются.
                        frame.map_or_else(|| self.heading(i), |f| f.heading).rotate(out)
                    } else {
                        let m = -centroid / c.bonds.len() as f32;
                        if m.length_squared() > 1.0 { m.normalize() } else { c.out_dir }
                    };
                    if c.kind == CellType::Motor {
                        let own = if frame.is_some() { 1.0 - p.body_thrust.min(1.0) } else { 1.0 };
                        f += self.motor_push(i, out_dir, p) * own;
                    }
                    if let Some(frame) = frame {
                        f += frame.thrust_at(c.pos, w);
                    }
                    f += Vec2::new(hash_signed(tick, 2 * i as u64), hash_signed(tick, 2 * i as u64 + 1)) * p.brownian;
                    let glide = drift.get(c.organism as usize).copied().unwrap_or_default();
                    let mut vel = c.vel * p.inertia + glide + f * p.mobility;
                    let sp = vel.length();
                    if sp > p.max_speed {
                        vel *= p.max_speed / sp;
                    }
                    if !walls.is_empty() {
                        vel = walls.stop(c.pos, vel, ri);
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

    /// Слипаются ли соприкоснувшиеся клетки одного тела. По чертежу — только соседние места,
    /// иначе изогнувшееся тело склеилось бы в ком и потеряло форму.
    fn may_stick(&self, a: &Cell, b: &Cell) -> bool {
        if self.params.body_plan == 0 {
            return true;
        }
        let plan = &self.genome(a.genome).plan.0;
        match (plan.get(a.slot as usize), plan.get(b.slot as usize)) {
            (Some(x), Some(y)) => x.touches(*y),
            _ => plan.is_empty(),
        }
    }

    pub(crate) fn apply_bite(&mut self, i: usize, j: usize, amount: f32, p: &Params) {
        if !self.cells[i].alive || !self.cells[j].alive {
            return;
        }
        let mut amt = amount;
        // Броня держит укус сама и прикрывает соседей, с которыми связана, но только с той стороны, где стоит:
        // оболочка из брони — это форма тела, которая защищает всё, что под ней.
        let cover = if self.cells[j].kind == CellType::Armor {
            1.0
        } else {
            let from = wrap_delta(self.cells[i].pos - self.cells[j].pos, p.world_size);
            let plate = |b: &CellRef| {
                let o = &self.cells[b.idx as usize];
                if o.kind != CellType::Armor {
                    0.0
                } else if wrap_delta(o.pos - self.cells[j].pos, p.world_size).dot(from) > 0.0 {
                    1.0
                } else {
                    1.0 - p.armor_skin.clamp(0.0, 1.0)
                }
            };
            (self.cells[j].bonds.iter().map(plate).sum::<f32>() * p.armor_shield).min(1.0)
        };
        amt *= 1.0 - p.armor_protection * cover;
        // Крупный организм труднее прокусить: одиночка получает укус целиком,
        // организм из 10 клеток (при size_protection = 1) — втрое слабее, из 100 — в 5.6 раза.
        let size = self.cells[j].org_size.max(1) as f32;
        amt /= 1.0 + p.size_protection * size.ln();
        // Гонка размеров: важно, кто из двоих крупнее.
        let biter = self.cells[i].org_size.max(1) as f32;
        amt *= (biter / size).powf(p.size_advantage).clamp(0.25, 4.0);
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
        // То же, но от клеток одного тела: (ячейка, организм) → своё. Они друг другу не соперники.
        let mut own_photo: HashMap<(u32, u32), u16> = HashMap::new();
        let mut own_demand: HashMap<(u32, u32), f32> = HashMap::new();
        for c in &self.cells {
            if !c.alive {
                continue;
            }
            let kin = p.kin_tolerance > 0.0 && c.org_size > 1;
            if c.kind == CellType::Photo {
                let li = self.light.index(c.pos);
                photo[li] += 1;
                if kin {
                    *own_photo.entry((li as u32, c.organism)).or_default() += 1;
                }
            }
            let ni = self.nutrients.index(c.pos);
            demand[ni] += absorb_rate(c.kind, p);
            if kin {
                *own_demand.entry((ni as u32, c.organism)).or_default() += absorb_rate(c.kind, p);
            }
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
                    cost /= (c.org_size.max(1) as f32).powf(p.size_saving);
                    let mut photo_gain = 0.0;
                    if c.kind == CellType::Photo {
                        let li = light.index(c.pos);
                        let n = photo[li].max(1) as f32;
                        // Свет ячейки делят все, но сверх того толпа теряет его только из-за чужих.
                        let own = own_photo.get(&(li as u32, c.organism)).map_or(1.0, |&k| k as f32);
                        let rivals = n - (own - 1.0).max(0.0) * p.kin_tolerance;
                        let share = (p.light_cap_per_cell / n).min(1.0)
                            * (p.light_cap_per_cell / rivals).min(1.0).powf(p.shading - 1.0);
                        photo_gain = light.sample(c.pos) * p.light_gain * share;
                    }
                    let ni = nutrients.index(c.pos);
                    let share = absorb_rate(c.kind, p) / demand[ni].max(1.0);
                    let mine = absorb_rate(c.kind, p);
                    let own = own_demand.get(&(ni as u32, c.organism)).map_or(mine, |&d| d);
                    let eaters = (demand[ni] - (own - mine).max(0.0) * p.kin_tolerance) / p.mouth_absorb_rate.max(1e-6);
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
        // Кровоток: у тела с чертежом сытость общая (тоже консервативно).
        if p.blood_flow > 0.0 && p.body_plan > 0 {
            let mut body = vec![(0f32, 0f32); self.cells.len()];
            let flows = |c: &Cell| c.alive && c.slot != NO_SLOT && !c.bonds.is_empty();
            for c in self.cells.iter().filter(|c| flows(c)) {
                let b = &mut body[c.organism as usize];
                *b = (b.0 + c.energy, b.1 + 1.0);
            }
            self.cells.par_iter_mut().filter(|c| flows(c)).for_each(|c| {
                let (sum, n) = body[c.organism as usize];
                c.energy += (sum / n - c.energy) * p.blood_flow.min(1.0);
            });
        }
    }

    /// Готова ли клетка делиться: хочет, сыта и отдохнула от прошлого деления.
    fn can_divide(&self, c: &Cell) -> bool {
        let p = &self.params;
        c.alive
            && c.want_divide > 0.5
            && c.energy > p.divide_energy
            && c.age.saturating_sub(c.last_division) >= p.divide_cooldown
    }

    fn development_pass(&mut self, p: &Params) {
        if p.body_plan > 0 {
            self.adopt_plans();
        }
        if p.body_plan > 0 && p.brain_wires > 0 {
            // Геном прежних законов: мозг снимается с его общих весов.
            for s in self.genomes.iter_mut().flatten().filter(|s| !s.g.brain.fits(&s.g.plan)) {
                s.g.brain = Brain::from_genome(&s.g);
            }
        }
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
            // Место в чертеже задаёт тип раз и навсегда, а тело не рассыпается само.
            let has_plan = !genomes[c.genome as usize].as_ref().unwrap().g.plan.0.is_empty();
            let planned = p.body_plan > 0 && has_plan && c.slot != NO_SLOT;
            if planned {
                c.adhesion = 1.0;
            }
            if c.age < p.differentiation_age && !planned {
                let logits = &o[O_TYPE..O_TYPE + NUM_TYPES];
                let (best, bv) = logits
                    .iter()
                    .enumerate()
                    .fold((0, f32::MIN), |acc, (k, &v)| if v > acc.1 { (k, v) } else { acc });
                // Переучиваться может только клетка, которой есть чем заплатить (см. `retype_cost`).
                let free = c.kind == CellType::Stem || c.age < p.youth;
                let affordable = free || c.energy > p.retype_cost;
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
                if old != CellType::Stem && self.cells[i].age >= p.youth {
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
                && !self.is_planned(c)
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
        let candidates: Vec<usize> = (0..self.cells.len()).filter(|&i| self.can_divide(&self.cells[i])).collect();
        if p.body_plan > 0 {
            // Клетки вне чертежа доживают своё, не делясь.
            let planned: Vec<usize> = candidates.into_iter().filter(|&i| self.is_planned(&self.cells[i])).collect();
            self.grow_bodies(&planned);
            return;
        }
        for i in candidates {
            if self.alive_count >= p.max_cells {
                break;
            }
            // Клетка могла только что отдать дочь в спору соседа.
            if self.can_divide(&self.cells[i]) {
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
                    // Врождённые связи не отсыхают и достают через всё тело.
                    let innate = p.brain_wires > 0 && (c.slot as usize) < g.brain.nodes.len();
                    c.syn.retain_mut(|s| {
                        let j = s.pre.idx as usize;
                        if vers[j] != s.pre.ver || orgs[j] != org {
                            return false;
                        }
                        if innate {
                            return true;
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
                if !c.alive || c.kind != CellType::Neuron || c.energy < 0.3 || self.brain_of(c).is_some() {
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
        self.chunks_pass(p);
        if self.tick % 5 == 0 {
            self.nutrients.diffuse(p.nutrient_diffusion);
        }
    }

    /// Жерла: стареют, бросают куски еды (без `chunk_food` — выдают её пятном), погасшие появляются в новом месте.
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
            if p.chunk_food > 0.0 {
                // Куски вылетают редко, но в среднем жерло отдаёт столько же.
                if self.rng.chance(total / p.chunk_food) {
                    let chunk = Chunk::thrown(&mut self.rng, pos, p.chunk_food, p.chunk_throw);
                    emitted += chunk.food as f64;
                    self.chunks.push(chunk);
                }
                continue;
            }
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

    /// Куски еды: летят, тормозят, крошатся; рты, которые касаются куска, отгрызают от него.
    fn chunks_pass(&mut self, p: &Params) {
        const CRUMB: f32 = 0.5;
        let Self { chunks, cells, grid, walls, nutrients, .. } = self;
        let w = p.world_size;
        let mut mouths = Vec::new();
        for c in chunks.iter_mut() {
            let r = c.radius();
            if !walls.is_empty() {
                // О камень кусок гасит ход, поэтому сквозь стену его не пробросить.
                if walls.distance(c.pos + c.vel) < 0.0 {
                    c.vel *= 0.3;
                }
                c.vel = walls.stop(c.pos, c.vel, r.min(6.0));
            }
            c.pos = (c.pos + c.vel).rem_euclid(Vec2::splat(w));
            c.vel *= Chunk::GLIDE;
            mouths.clear();
            // Сетка помнит, где клетки были в начале тика, поэтому поиск с запасом.
            grid.for_each_near(c.pos, r + 12.0, |j| {
                let o = &cells[j as usize];
                if o.alive && o.kind == CellType::Mouth && wrap_delta(o.pos - c.pos, w).length() < r + o.radius() {
                    mouths.push(j as usize);
                }
            });
            if c.vel.length() > Chunk::CATCH {
                mouths.clear();
            }
            let share = c.food / mouths.len().max(1) as f32;
            for &j in &mouths {
                let bite = p.chunk_bite.min(share).min((p.max_energy - cells[j].energy).max(0.0));
                cells[j].energy += bite;
                c.food -= bite;
            }
            let crumbs = if c.food < CRUMB { c.food } else { c.food * p.chunk_melt.clamp(0.0, 1.0) };
            nutrients.add(c.pos, crumbs);
            c.food -= crumbs;
        }
        chunks.retain(|c| c.food >= CRUMB * 0.5);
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
