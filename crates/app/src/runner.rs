//! Владение миром, прогон симуляции в фоновом потоке, выбор организма, сохранения.
//!
//! Мир «живёт» в главном потоке с `First` по `PostUpdate` кадра: его читают рендер, интерфейс и
//! выбор организма, и все они видят одно согласованное состояние. В `Last` мир отдаётся потоку
//! симуляции и шагает, пока главный поток ждёт отрисовку и vsync, а в `First` следующего кадра
//! возвращается. Поэтому остальной код работает с `sim.world` как с обычным полем.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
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
    /// Seed только что созданного мира: интерфейс забирает его и показывает в поле.
    pub created_seed: Option<u64>,
    worker: SimWorker,
}

struct Job {
    world: World,
    max_ticks: u32,
    /// Бюджет времени от момента передачи мира.
    max_ms: f32,
}

/// Поток симуляции. Пока настоящий мир у него, в `SimState::world` лежит пустая заглушка.
struct SimWorker {
    tx: mpsc::Sender<Job>,
    rx: Mutex<mpsc::Receiver<World>>,
    stop: Arc<AtomicBool>,
    placeholder: Option<World>,
    /// Мир сейчас в потоке; тик и время, когда его отдали.
    away: Option<(u64, Instant)>,
}

impl SimWorker {
    fn spawn() -> Self {
        let (tx, job_rx) = mpsc::channel::<Job>();
        let (res_tx, rx) = mpsc::channel::<World>();
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        std::thread::Builder::new()
            .name("sim".into())
            .spawn(move || {
                for Job { mut world, max_ticks, max_ms } in job_rx {
                    let t = Instant::now();
                    let mut n = 0;
                    while n < max_ticks && !flag.load(Ordering::Acquire) && t.elapsed().as_secs_f32() * 1000.0 < max_ms {
                        world.step();
                        n += 1;
                    }
                    if res_tx.send(world).is_err() {
                        break;
                    }
                }
            })
            .expect("не запустить поток симуляции");
        let placeholder = World::new(
            Params { world_size: 40.0, field_res: 20.0, initial_cells: 0, min_cells: 0, light_spots: 0, ..Params::default() },
            0,
        );
        Self { tx, rx: Mutex::new(rx), stop, placeholder: Some(placeholder), away: None }
    }
}

impl SimState {
    pub fn new(load: Option<String>) -> Self {
        let seed = sim::rng::random_seed();
        let loaded = load
            .and_then(|p| match World::load(&p) {
                Ok(w) => Some(w),
                Err(e) => {
                    eprintln!("Не удалось загрузить {p}: {e}");
                    None
                }
            });
        let created_seed = if loaded.is_none() { Some(seed) } else { None };
        let world = loaded.unwrap_or_else(|| World::new(Params::default(), seed));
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
            created_seed,
            worker: SimWorker::spawn(),
        }
    }

    /// Отдать мир потоку симуляции.
    fn send_to_worker(&mut self, max_ticks: u32, max_ms: f32) {
        if self.worker.away.is_some() {
            return;
        }
        let placeholder = self.worker.placeholder.take().expect("заглушка мира");
        let world = std::mem::replace(&mut self.world, placeholder);
        let tick = world.tick;
        self.worker.stop.store(false, Ordering::Release);
        self.worker.tx.send(Job { world, max_ticks, max_ms }).expect("поток симуляции упал");
        self.worker.away = Some((tick, Instant::now()));
    }

    /// Забрать мир обратно (ждёт, пока поток доделает текущий тик). Возвращает тик на момент отдачи.
    fn take_from_worker(&mut self, interrupt: bool) -> Option<u64> {
        let (tick, _) = self.worker.away.take()?;
        if interrupt {
            self.worker.stop.store(true, Ordering::Release);
        }
        let world = self.worker.rx.lock().unwrap().recv().expect("поток симуляции упал");
        self.worker.placeholder = Some(std::mem::replace(&mut self.world, world));
        Some(tick)
    }

    pub fn notify(&mut self, s: impl Into<String>) {
        self.message = Some((s.into(), Instant::now()));
    }

    /// `keep_laws` — с законами и размером открытого мира, иначе с умолчаниями: мир из старого
    /// сохранения живёт по прежним законам и не должен незаметно передать их новому.
    pub fn new_world(&mut self, seed: u64, keep_laws: bool) {
        let params = if keep_laws { self.world.params.clone() } else { Params::default() };
        self.world = World::new(params, seed);
        self.selected = None;
        self.created_seed = Some(seed);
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

/// `First`: вернуть мир из потока симуляции, обновить счётчики, автосейв и выбор.
pub fn take_world(mut sim: ResMut<SimState>, time: Res<Time>) {
    // В турбо-режиме прерываем поток сразу, иначе даём ему добить `ticks_per_frame` в бюджете.
    let turbo = sim.turbo;
    let sent = sim.take_from_worker(turbo);
    let done = sent.map(|t| (sim.world.tick - t) as u32).unwrap_or(0);
    sim.ticks_this_frame = done;
    if let Some(t) = sent {
        let every = sim.autosave_every;
        if every > 0 && sim.world.tick / every > t / every {
            sim.save(AUTO_SAVE);
        }
    }
    let dt = time.delta_secs().max(1e-4);
    let inst = sim.ticks_this_frame as f32 / dt;
    sim.tps = sim.tps * 0.95 + inst * 0.05;
    sim.refresh_selection();
}

/// `Last`: отдать мир потоку симуляции до следующего кадра.
pub fn send_world(mut sim: ResMut<SimState>) {
    if sim.paused {
        return;
    }
    // Турбо: шагать, пока главный поток не попросит мир назад (не дольше 100 мс, например если
    // окно свёрнуто и кадры не идут). Обычный режим: `ticks_per_frame` с бюджетом 14 мс, как раньше.
    let (max_ticks, max_ms) = if sim.turbo { (u32::MAX, 100.0) } else { (sim.ticks_per_frame, 14.0) };
    sim.send_to_worker(max_ticks, max_ms);
}
