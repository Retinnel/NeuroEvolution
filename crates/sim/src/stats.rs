use serde::{Deserialize, Serialize};

use crate::genome::NUM_TYPES;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Sample {
    pub tick: u64,
    pub cells: u32,
    pub organisms: u32,
    pub multicell: u32,
    pub max_size: u32,
    pub mean_multi_size: f32,
    pub types: [u32; NUM_TYPES],
    pub synapses: u32,
    pub genomes: u32,
    pub max_generation: u32,
    pub mean_generation: f32,
    /// Доля нейронов, сенсоров и моторов среди клеток многоклеточных. До версии 6 сюда входили
    /// и рты, поэтому на графиках старых миров виден скачок вниз.
    pub neural_fraction: f32,
    /// Организмы с дугой сенсор → эффектор (любой, включая прямой рефлекс).
    pub arc_orgs: u32,
    /// Организмы с дугой через интернейрон.
    pub arc_neuron_orgs: u32,
    /// Наибольший организм с дугой через интернейрон (клеток) и число нейронов в самом «умном».
    pub arc_max_size: u32,
    pub arc_max_neurons: u32,
    /// Средняя флуктуация |trace − mean| моторов, до которых доходит сигнал от сенсоров:
    /// ~0 — моторы «залипли», заметно больше — реально управляются.
    pub arc_motor_fluct: f32,
    /// Энергия мира (клетки + питательные вещества) и в клетках отдельно.
    pub energy_total: f32,
    pub energy_cells: f32,
}

/// Журнал энергии мира с начала симуляции. Энергия мира = энергия живых клеток + питательные
/// вещества; она меняется только через эти потоки, всё остальное (укусы, всасывание, перетекание
/// по связям, диффузия) её лишь перекладывает. Тест `energy_is_accounted` проверяет это равенство.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct EnergyLedger {
    /// Фотосинтез.
    pub photo_in: f64,
    /// Самовосстановление питательных веществ.
    pub regen_in: f64,
    /// Жерла.
    pub vent_in: f64,
    /// Самозарождение случайных клеток.
    pub spawn_in: f64,
    /// Смерть: `body_value` трупа минус списанный отрицательный остаток энергии.
    pub death_in: f64,
    /// Метаболизм: базовая цена, цена типа, синапсов и работы моторов.
    pub metabolism_out: f64,
    /// Цена деления.
    pub divide_out: f64,
    /// Доход сверх `max_energy`, который клетка не смогла удержать.
    pub overflow_out: f64,
    /// Распад питательных веществ.
    pub decay_out: f64,
}

impl EnergyLedger {
    pub fn net(&self) -> f64 {
        self.photo_in + self.regen_in + self.vent_in + self.spawn_in + self.death_in
            - self.metabolism_out
            - self.divide_out
            - self.overflow_out
            - self.decay_out
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Stats {
    pub samples: Vec<Sample>,
    /// Каждый `50 * stride` тиков пишется сэмпл; при переполнении история прореживается.
    pub stride: u64,
    pub births: u64,
    pub deaths: u64,
    pub spores: u64,
    pub syn_grown: u64,
    pub syn_pruned: u64,
    /// Распады организмов, давшие фрагментам мутировавший геном.
    pub fragments: u64,
    pub energy: EnergyLedger,
}

impl Default for Stats {
    fn default() -> Self {
        Self {
            samples: Vec::new(),
            stride: 1,
            births: 0,
            deaths: 0,
            spores: 0,
            syn_grown: 0,
            syn_pruned: 0,
            fragments: 0,
            energy: EnergyLedger::default(),
        }
    }
}

pub const MAX_SAMPLES: usize = 3000;

impl Stats {
    pub fn push(&mut self, s: Sample) {
        self.samples.push(s);
        if self.samples.len() >= MAX_SAMPLES {
            let kept: Vec<Sample> = self.samples.iter().step_by(2).cloned().collect();
            self.samples = kept;
            self.stride *= 2;
        }
    }
}
