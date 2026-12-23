//! Геном: регуляторная сеть развития + параметры нервной системы и пластичности.

use serde::{Deserialize, Serialize};

use crate::brain::Brain;
use crate::plan::Plan;
use crate::rng::Rng;

pub const NUM_TYPES: usize = 7;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[repr(u8)]
pub enum CellType {
    #[default]
    Stem = 0,
    Photo = 1,
    Mouth = 2,
    Motor = 3,
    Sensor = 4,
    Neuron = 5,
    Armor = 6,
}

impl CellType {
    pub const ALL: [CellType; NUM_TYPES] = [
        CellType::Stem,
        CellType::Photo,
        CellType::Mouth,
        CellType::Motor,
        CellType::Sensor,
        CellType::Neuron,
        CellType::Armor,
    ];

    pub fn from_index(i: usize) -> Self {
        Self::ALL[i.min(NUM_TYPES - 1)]
    }

    pub fn name(self) -> &'static str {
        match self {
            CellType::Stem => "Стволовая",
            CellType::Photo => "Фотосинтез",
            CellType::Mouth => "Рот",
            CellType::Motor => "Мотор",
            CellType::Sensor => "Сенсор",
            CellType::Neuron => "Нейрон",
            CellType::Armor => "Броня",
        }
    }

    pub fn radius(self) -> f32 {
        match self {
            CellType::Photo => 5.5,
            CellType::Armor => 5.5,
            CellType::Neuron => 4.0,
            CellType::Sensor => 4.5,
            _ => 5.0,
        }
    }

    /// Насколько клетка проводит нервный сигнал и как быстро реагирует.
    pub fn neural_tau(self) -> f32 {
        match self {
            CellType::Neuron | CellType::Sensor => 0.5,
            CellType::Motor | CellType::Mouth => 0.35,
            _ => 0.15,
        }
    }

    pub fn is_neural(self) -> bool {
        matches!(self, CellType::Neuron | CellType::Sensor | CellType::Motor | CellType::Mouth)
    }
}

pub const MORPHO: usize = 4;
pub const MEMORY: usize = 3;
pub const SENSE_CH: usize = 4;

pub const GRN_IN: usize = 16;
pub const GRN_HID: usize = 12;
pub const O_DIVIDE: usize = 0;
pub const O_SPORE: usize = 1;
pub const O_ANGLE: usize = 2;
pub const O_ADHESION: usize = 3;
pub const O_TYPE: usize = 4;
pub const O_MORPHO: usize = O_TYPE + NUM_TYPES;
pub const O_MEMORY: usize = O_MORPHO + MORPHO;
pub const GRN_OUT: usize = O_MEMORY + MEMORY;

/// Индексы коэффициентов пластичности: η, A, B, C, D.
pub const P_ETA: usize = 0;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Genome {
    pub id: u64,
    pub parent: u64,
    pub generation: u32,
    /// Оттенок линии (для отрисовки), дрейфует при мутациях.
    pub hue: f32,

    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,

    /// Начальный вес синапса [тип пре][тип пост].
    pub syn_init: [[f32; NUM_TYPES]; NUM_TYPES],
    pub bias: [f32; NUM_TYPES],
    pub sensor_tuning: [f32; SENSE_CH],
    /// η, A, B, C, D для Δw = η(A·pre·post + B·pre + C·post + D)
    pub plasticity: [f32; 5],
    pub grow_threshold: f32,
    pub prune_threshold: f32,
    pub max_synapses: u8,
    pub axon_range: f32,

    pub mutation_rate: f32,

    /// Чертёж тела; пустой — тело растёт по прежним законам. В сейве лежит отдельно, после мира
    /// (`World::save`): так формат самого генома не меняется и старые миры загружаются.
    #[serde(skip)]
    pub plan: Plan,
    /// Врождённый мозг тела с чертежом; пустой — веса задают `syn_init`, `bias` и `sensor_tuning`. В сейве
    /// тоже лежит после мира.
    #[serde(skip)]
    pub brain: Brain,
}

fn rand_vec(rng: &mut Rng, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| rng.normal() * scale).collect()
}

impl Genome {
    pub fn random(rng: &mut Rng, id: u64) -> Self {
        let s1 = 1.2 / (GRN_IN as f32).sqrt();
        let s2 = 1.2 / (GRN_HID as f32).sqrt();
        let mut b2 = rand_vec(rng, GRN_OUT, 0.5);
        // Чуть подталкиваем случайные геномы к делению, чтобы жизнь вообще стартовала.
        b2[O_DIVIDE] += 1.0;
        let mut syn_init = [[0.0; NUM_TYPES]; NUM_TYPES];
        for row in syn_init.iter_mut() {
            for w in row.iter_mut() {
                *w = rng.normal() * 0.6;
            }
        }
        // Врождённый рефлекс предков: сенсор тянет к еде и включает соседний мотор. Без него в половине
        // случаев глаз уводил бы от еды, и первые зрячие тела вымирали, не успев ничему научиться.
        syn_init[CellType::Sensor as usize][CellType::Motor as usize] += 1.5;
        let mut bias = [0.0; NUM_TYPES];
        for b in bias.iter_mut() {
            *b = rng.normal() * 0.3;
        }
        // Холостой ход: без сигнала мотор слегка тянет и рыщет, а не стоит.
        bias[CellType::Motor as usize] += 0.3;
        let mut sensor_tuning = [0.0; SENSE_CH];
        for t in sensor_tuning.iter_mut() {
            *t = rng.normal() * 1.0;
        }
        sensor_tuning[1] += 1.5;
        Self {
            id,
            parent: 0,
            generation: 0,
            hue: rng.f32(),
            w1: rand_vec(rng, GRN_HID * GRN_IN, s1),
            b1: rand_vec(rng, GRN_HID, 0.3),
            w2: rand_vec(rng, GRN_OUT * GRN_HID, s2),
            b2,
            syn_init,
            bias,
            sensor_tuning,
            plasticity: [
                // Предки учатся медленно: быстрый случайный Хебб стирал врождённый рефлекс за сотни тиков.
                rng.f32() * 0.002,
                rng.normal() * 0.5,
                rng.normal() * 0.1,
                rng.normal() * 0.1,
                rng.normal() * 0.02,
            ],
            grow_threshold: 0.05 + rng.f32() * 0.2,
            prune_threshold: 0.05 + rng.f32() * 0.1,
            max_synapses: 4 + rng.below(6) as u8,
            axon_range: 20.0 + rng.f32() * 30.0,
            mutation_rate: 0.03,
            plan: Plan::default(),
            brain: Brain::default(),
        }
    }

    /// Прогон регуляторной сети. Выходы линейные, активации применяет вызывающий.
    pub fn grn(&self, input: &[f32; GRN_IN], out: &mut [f32; GRN_OUT]) {
        let mut hidden = [0.0f32; GRN_HID];
        for (h, hv) in hidden.iter_mut().enumerate() {
            let row = &self.w1[h * GRN_IN..(h + 1) * GRN_IN];
            let mut s = self.b1[h];
            for k in 0..GRN_IN {
                s += row[k] * input[k];
            }
            *hv = s.tanh();
        }
        for (o, ov) in out.iter_mut().enumerate() {
            let row = &self.w2[o * GRN_HID..(o + 1) * GRN_HID];
            let mut s = self.b2[o];
            for k in 0..GRN_HID {
                s += row[k] * hidden[k];
            }
            *ov = s;
        }
    }

    pub fn mutated(&self, rng: &mut Rng, id: u64) -> Self {
        let mut g = self.clone();
        g.id = id;
        g.parent = self.id;
        g.generation = self.generation + 1;
        // Самоадаптирующаяся скорость мутации.
        g.mutation_rate = (g.mutation_rate * (rng.normal() * 0.15).exp()).clamp(0.003, 0.25);
        let p = g.mutation_rate;

        let mut mutate = |v: &mut f32, sigma: f32| {
            if rng.chance(p) {
                if rng.chance(0.05) {
                    *v = rng.normal() * sigma * 3.0;
                } else {
                    *v += rng.normal() * sigma;
                }
            }
        };
        for v in g.w1.iter_mut() {
            mutate(v, 0.25);
        }
        for v in g.b1.iter_mut() {
            mutate(v, 0.2);
        }
        for v in g.w2.iter_mut() {
            mutate(v, 0.25);
        }
        for v in g.b2.iter_mut() {
            mutate(v, 0.2);
        }
        for row in g.syn_init.iter_mut() {
            for v in row.iter_mut() {
                mutate(v, 0.3);
            }
        }
        for v in g.bias.iter_mut() {
            mutate(v, 0.15);
        }
        for v in g.sensor_tuning.iter_mut() {
            mutate(v, 0.3);
        }
        mutate(&mut g.plasticity[0], 0.001);
        for v in g.plasticity[1..].iter_mut() {
            mutate(v, 0.1);
        }
        g.plasticity[0] = g.plasticity[0].clamp(0.0, 0.05);
        mutate(&mut g.grow_threshold, 0.03);
        g.grow_threshold = g.grow_threshold.clamp(0.0, 1.0);
        mutate(&mut g.prune_threshold, 0.02);
        g.prune_threshold = g.prune_threshold.clamp(0.0, 0.5);
        mutate(&mut g.axon_range, 5.0);
        g.axon_range = g.axon_range.clamp(8.0, 90.0);
        if rng.chance(p) {
            let d: i32 = if rng.chance(0.5) { 1 } else { -1 };
            g.max_synapses = (g.max_synapses as i32 + d).clamp(1, 24) as u8;
        }
        g.hue = (g.hue + rng.normal() * 0.015).rem_euclid(1.0);
        g
    }
}
