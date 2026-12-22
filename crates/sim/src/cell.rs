use glam::Vec2;
use serde::{Deserialize, Serialize};

use crate::genome::{CellType, MEMORY, MORPHO};

/// Ссылка на клетку с поколением слота: если клетка умерла и слот переиспользован, ссылка «протухает».
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CellRef {
    pub idx: u32,
    pub ver: u32,
}

/// Входящий синапс (хранится у постсинаптической клетки).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Synapse {
    pub pre: CellRef,
    pub w: f32,
    /// Тик рождения синапса (для подсветки новых связей).
    pub born: u64,
    /// Сколько проверок подряд синапс был слабым.
    pub idle: u16,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Cell {
    pub alive: bool,
    pub ver: u32,
    pub genome: u32,

    pub pos: Vec2,
    pub vel: Vec2,
    /// Собственная полярность (для одиночной клетки).
    pub dir: Vec2,
    /// Внешняя нормаль относительно соседей по ткани (куда смотрят сенсоры и тянут моторы).
    pub out_dir: Vec2,

    pub kind: CellType,
    pub energy: f32,
    pub age: u32,
    pub max_age: u32,
    pub last_division: u32,

    pub bonds: Vec<CellRef>,
    pub syn: Vec<Synapse>,

    pub act: f32,
    /// Быстрое (~10 тиков) и медленное (~200 тиков) скользящие средние активности.
    /// Их разность — «колебание» клетки; совместные колебания двух клеток растят синапс.
    pub trace: f32,
    pub mean: f32,
    pub stim: f32,

    pub morpho: [f32; MORPHO],
    pub memory: [f32; MEMORY],
    pub adhesion: f32,
    pub want_divide: f32,
    pub want_spore: f32,
    pub div_angle: f32,

    /// Корень связной компоненты (id организма) и её размер.
    pub organism: u32,
    pub org_size: u32,

    pub born_tick: u64,
    /// Для визуализации: последний укус / последнее удаление синапса.
    pub last_bite_tick: u64,
    pub last_prune_tick: u64,

    /// Место в чертеже тела (`plan::NO_SLOT` — вне чертежа). В сейве лежит отдельно, как и чертежи.
    #[serde(skip)]
    pub slot: u16,
}

impl Cell {
    pub fn radius(&self) -> f32 {
        self.kind.radius()
    }

    pub fn is_bonded_to(&self, r: CellRef) -> bool {
        self.bonds.iter().any(|b| b.idx == r.idx)
    }

    pub fn has_input_from(&self, idx: u32) -> bool {
        self.syn.iter().any(|s| s.pre.idx == idx)
    }
}
