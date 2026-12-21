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
    /// Средняя доля нейральных клеток (нейрон+сенсор+мотор+рот) в многоклеточных.
    pub neural_fraction: f32,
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
}

impl Default for Stats {
    fn default() -> Self {
        Self { samples: Vec::new(), stride: 1, births: 0, deaths: 0, spores: 0, syn_grown: 0, syn_pruned: 0 }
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
