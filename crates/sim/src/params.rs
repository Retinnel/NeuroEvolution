use serde::{Deserialize, Serialize};

use crate::genome::NUM_TYPES;

/// Все «физические константы» мира. Меняются из UI на лету.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Params {
    pub world_size: f32,
    pub max_cells: usize,
    /// Если клеток меньше — самозарождаются случайные одноклеточные.
    pub min_cells: usize,
    pub initial_cells: usize,

    // --- физика ---
    pub repulsion: f32,
    pub bond_stiffness: f32,
    pub bond_break_stretch: f32,
    pub inertia: f32,
    pub mobility: f32,
    pub max_speed: f32,
    pub motor_force: f32,
    pub brownian: f32,
    pub max_bonds: usize,

    // --- энергия ---
    pub max_energy: f32,
    pub base_cost: f32,
    pub type_cost: [f32; NUM_TYPES],
    pub motor_act_cost: f32,
    pub synapse_cost: f32,
    pub light_gain: f32,
    /// Сколько «полных» фотосинтетиков кормит одна ячейка сетки света.
    pub light_cap_per_cell: f32,
    pub absorb_rate: f32,
    pub mouth_absorb_rate: f32,
    pub bite: f32,
    pub bite_efficiency: f32,
    pub armor_protection: f32,
    pub share_rate: f32,
    pub body_value: f32,

    // --- деление / развитие ---
    pub divide_energy: f32,
    pub divide_cost: f32,
    pub divide_cooldown: u32,
    pub differentiation_age: u32,
    pub max_age: u32,
    pub grn_interval: u64,

    // --- нервная система ---
    pub struct_interval: u64,
    pub sensor_range: f32,

    // --- среда ---
    pub field_res: f32,
    pub nutrient_regen: f32,
    pub nutrient_cap: f32,
    pub nutrient_diffusion: f32,
    pub light_base: f32,
    pub light_spots: usize,
    pub day_length: f32,
    pub night_light: f32,
    pub spot_speed: f32,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            world_size: 1600.0,
            max_cells: 25_000,
            min_cells: 250,
            initial_cells: 800,

            repulsion: 0.35,
            bond_stiffness: 0.25,
            bond_break_stretch: 2.6,
            inertia: 0.55,
            mobility: 0.9,
            max_speed: 2.5,
            motor_force: 0.9,
            brownian: 0.05,
            max_bonds: 6,

            max_energy: 3.0,
            base_cost: 0.0035,
            //          Stem   Photo  Mouth  Motor  Sensor Neuron Armor
            type_cost: [0.000, 0.002, 0.004, 0.003, 0.003, 0.002, 0.004],
            motor_act_cost: 0.006,
            synapse_cost: 0.0003,
            light_gain: 0.045,
            light_cap_per_cell: 1.5,
            absorb_rate: 0.006,
            mouth_absorb_rate: 0.03,
            bite: 0.25,
            bite_efficiency: 0.8,
            armor_protection: 0.85,
            share_rate: 0.08,
            body_value: 0.3,

            divide_energy: 1.6,
            divide_cost: 0.25,
            divide_cooldown: 40,
            differentiation_age: 400,
            max_age: 3000,
            grn_interval: 4,

            struct_interval: 20,
            sensor_range: 60.0,

            field_res: 20.0,
            nutrient_regen: 0.0004,
            nutrient_cap: 1.0,
            nutrient_diffusion: 0.08,
            light_base: 0.06,
            light_spots: 5,
            day_length: 6000.0,
            night_light: 0.25,
            spot_speed: 1.0,
        }
    }
}
