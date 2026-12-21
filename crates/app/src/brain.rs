//! Запись активности всех клеток выбранного организма во времени — «кальциевая визуализация»
//! как при записи мозга рыбки данио или мухи: строка = клетка, столбец = момент времени.

use std::collections::VecDeque;

use bevy::prelude::*;
use sim::{CellRef, CellType};

use crate::runner::SimState;

pub const COLS: usize = 320;
pub const MAX_ROWS: usize = 256;

#[derive(Resource, Default)]
pub struct BrainRecorder {
    pub genome_id: Option<u64>,
    pub rows: Vec<CellRef>,
    pub kinds: Vec<CellType>,
    pub history: VecDeque<Vec<f32>>,
    pub version: u64,
}

impl BrainRecorder {
    fn reset(&mut self) {
        self.genome_id = None;
        self.rows.clear();
        self.kinds.clear();
        self.history.clear();
        self.version += 1;
    }

    /// Порядок строк для отображения: сенсоры → нейроны → моторы → рты → остальное.
    pub fn display_order(&self) -> Vec<usize> {
        let rank = |k: CellType| match k {
            CellType::Sensor => 0,
            CellType::Neuron => 1,
            CellType::Motor => 2,
            CellType::Mouth => 3,
            CellType::Photo => 4,
            CellType::Armor => 5,
            CellType::Stem => 6,
        };
        let mut o: Vec<usize> = (0..self.rows.len()).collect();
        o.sort_by_key(|&i| (rank(self.kinds[i]), i));
        o
    }
}

pub fn record(sim: Res<SimState>, mut rec: ResMut<BrainRecorder>) {
    let Some(sel) = &sim.selected else {
        if rec.genome_id.is_some() {
            rec.reset();
        }
        return;
    };
    if rec.genome_id != Some(sel.genome_id) {
        rec.reset();
        rec.genome_id = Some(sel.genome_id);
    }
    if sim.ticks_this_frame == 0 && !rec.history.is_empty() {
        return;
    }
    let world = &sim.world;
    for &m in &sel.members {
        if rec.rows.len() >= MAX_ROWS {
            break;
        }
        let r = world.cell_ref(m);
        if !rec.rows.contains(&r) {
            rec.rows.push(r);
            rec.kinds.push(world.cells[m as usize].kind);
        }
    }
    let mut col = Vec::with_capacity(rec.rows.len());
    for i in 0..rec.rows.len() {
        match world.resolve(rec.rows[i]) {
            Some(c) => {
                rec.kinds[i] = c.kind;
                col.push(c.act);
            }
            None => col.push(f32::NAN),
        }
    }
    rec.history.push_back(col);
    while rec.history.len() > COLS {
        rec.history.pop_front();
    }
    rec.version += 1;
}
