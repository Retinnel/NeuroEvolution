//! Владение миром, пошаговый прогон с бюджетом времени, выбор организма, сохранения.

use std::time::Instant;

use bevy::prelude::*;
use sim::{CellRef, Params, World};

pub const QUICK_SAVE: &str = "saves/quick.world";
pub const AUTO_SAVE: &str = "saves/autosave.world";

pub struct Selection {
    /// Клетка-«якорь», по которой мы отслеживаем организм.
    pub anchor: CellRef,
    pub genome_id: u64,
    pub org: u32,
    pub members: Vec<u32>,
    /// Клетка, открытая в инспекторе.
    pub focus: Option<CellRef>,
}

#[derive(Resource)]
pub struct SimState {
    pub world: World,
    pub paused: bool,
    pub ticks_per_frame: u32,
    pub turbo: bool,
    pub tps: f32,
    pub ticks_this_frame: u32,
    pub selected: Option<Selection>,
    pub follow: bool,
    pub autosave_every: u64,
    pub message: Option<(String, Instant)>,
}

impl SimState {
    pub fn new(load: Option<String>) -> Self {
        let world = load
            .and_then(|p| match World::load(&p) {
                Ok(w) => Some(w),
                Err(e) => {
                    eprintln!("Не удалось загрузить {p}: {e}");
                    None
                }
            })
            .unwrap_or_else(|| World::new(Params::default(), seed_from_time()));
        Self {
            world,
            paused: false,
            ticks_per_frame: 2,
            turbo: false,
            tps: 0.0,
            ticks_this_frame: 0,
            selected: None,
            follow: false,
            autosave_every: 50_000,
            message: None,
        }
    }

    pub fn notify(&mut self, s: impl Into<String>) {
        self.message = Some((s.into(), Instant::now()));
    }

    pub fn new_world(&mut self, seed: u64) {
        let params = self.world.params.clone();
        self.world = World::new(params, seed);
        self.selected = None;
        self.notify(format!("Новый мир, seed {seed}"));
    }

    pub fn save(&mut self, path: &str) {
        match self.world.save(path) {
            Ok(()) => self.notify(format!("Сохранено: {path}")),
            Err(e) => self.notify(format!("Ошибка сохранения: {e}")),
        }
    }

    pub fn load(&mut self, path: &str) {
        match World::load(path) {
            Ok(w) => {
                self.world = w;
                self.selected = None;
                self.notify(format!("Загружено: {path}"));
            }
            Err(e) => self.notify(format!("Ошибка загрузки {path}: {e}")),
        }
    }

    pub fn select_cell(&mut self, idx: u32) {
        let c = &self.world.cells[idx as usize];
        if !c.alive {
            return;
        }
        let anchor = self.world.cell_ref(idx);
        let genome_id = self.world.genome(c.genome).id;
        let org = c.organism;
        self.selected =
            Some(Selection { anchor, genome_id, org, members: self.world.organism_members(org), focus: Some(anchor) });
    }

    /// Выбрать организм с максимумом `score(клетки организма)`.
    fn select_best(&mut self, score: impl Fn(&sim::Cell) -> u32) {
        let mut per_org: std::collections::HashMap<u32, (u32, u32)> = std::collections::HashMap::new();
        for (i, c) in self.world.cells.iter().enumerate() {
            if c.alive {
                let e = per_org.entry(c.organism).or_insert((0, i as u32));
                e.0 += score(c);
            }
        }
        if let Some((_, &(_, cell))) = per_org.iter().max_by_key(|(_, v)| v.0) {
            self.select_cell(cell);
        }
    }

    pub fn select_largest(&mut self) {
        self.select_best(|_| 1);
    }

    pub fn select_most_neural(&mut self) {
        // Нейроны и сенсоры весят больше всего; если нервных клеток нет нигде — крупнейший.
        let any = self.world.cells.iter().any(|c| c.alive && c.org_size > 1 && c.kind.is_neural());
        if !any {
            return self.select_largest();
        }
        self.select_best(|c| match c.kind {
            sim::CellType::Neuron => 4,
            sim::CellType::Sensor | sim::CellType::Motor => 2,
            sim::CellType::Mouth => 1,
            _ => 0,
        } * u32::from(c.org_size > 1));
    }

    /// Организм мог потерять якорную клетку или поменять корень — переискиваем.
    pub fn refresh_selection(&mut self) {
        let Some(sel) = &mut self.selected else { return };
        let w = &self.world;
        let same_genome = |i: u32| {
            let c = &w.cells[i as usize];
            c.alive && w.genomes[c.genome as usize].as_ref().is_some_and(|g| g.g.id == sel.genome_id)
        };
        // Если организм распался, следим за крупнейшим уцелевшим фрагментом той же линии.
        let anchor_size = w.resolve(sel.anchor).map(|c| c.org_size).unwrap_or(0);
        let best = sel
            .members
            .iter()
            .copied()
            .filter(|&m| same_genome(m))
            .max_by_key(|&m| w.cells[m as usize].org_size);
        let anchor = match best {
            Some(b) if w.cells[b as usize].org_size > anchor_size => Some(b),
            _ if anchor_size > 0 => Some(sel.anchor.idx),
            other => other,
        };
        match anchor {
            None => self.selected = None,
            Some(i) => {
                sel.anchor = w.cell_ref(i);
                sel.org = w.cells[i as usize].organism;
                sel.members = w.organism_members(sel.org);
                if let Some(f) = sel.focus {
                    if w.resolve(f).is_none() {
                        sel.focus = None;
                    }
                }
            }
        }
    }
}

fn seed_from_time() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1)
}

pub fn step_sim(mut sim: ResMut<SimState>, time: Res<Time>) {
    sim.ticks_this_frame = 0;
    if !sim.paused {
        let start = Instant::now();
        let budget_ms = if sim.turbo { 45.0 } else { 14.0 };
        let target = if sim.turbo { u32::MAX } else { sim.ticks_per_frame };
        let mut n = 0;
        while n < target && start.elapsed().as_secs_f32() * 1000.0 < budget_ms {
            sim.world.step();
            n += 1;
            let every = sim.autosave_every;
            if every > 0 && sim.world.tick % every == 0 {
                sim.save(AUTO_SAVE);
            }
        }
        sim.ticks_this_frame = n;
    }
    let dt = time.delta_secs().max(1e-4);
    let inst = sim.ticks_this_frame as f32 / dt;
    sim.tps = sim.tps * 0.95 + inst * 0.05;
    sim.refresh_selection();
}
