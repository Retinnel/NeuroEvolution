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
    /// Защита от укусов по размеру организма-жертвы: укус делится на `1 + size_protection·ln(размер)`.
    pub size_protection: f32,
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
    /// Доля пищи, распадающаяся за тик: без распада градиенты вокруг жерл расползаются в ровный фон.
    pub nutrient_decay: f32,
    /// Число одновременно действующих жерл (точечных источников пищи).
    pub vents: usize,
    /// Сколько пищи жерло выдаёт за тик на пике.
    pub vent_rate: f32,
    /// Средняя продолжительность жизни жерла, тиков.
    pub vent_life: u32,

    // --- выгода многоклеточности ---
    /// Насколько дешевле базовый метаболизм у клетки, окружённой соседями по организму
    /// (0.4 — при `max_bonds` связях платит 60% `base_cost`): ткань теряет меньше энергии.
    pub tissue_saving: f32,

    // Поля ниже добавлены в версии 5. Новые скалярные параметры дописывать только в конец:
    // `World::load` вставляет их умолчания в старые сохранения (см. `missing_params_bytes`).
    /// Вероятность, что клетка с низкой адгезией оторвётся за один проход развития: рвётся тот,
    /// кто «хочет» этого долго, а не при первом же колебании.
    pub detach_chance: f32,
    /// Энергия, которую клетка теряет при отрыве (уходит в среду). Не хватает — остаётся в ткани.
    pub detach_cost: f32,
    /// Предел суммы |весов| входов клетки: сверх него все входы ослабляются пропорционально.
    pub syn_budget: f32,
    /// Усталость нейрона: из входа вычитается `fatigue · средняя активность` (за ~200 тиков).
    pub fatigue: f32,

    // Версия 6.
    /// Средняя скорость дрейфа жерла, px за тик (у каждого своя: от 0.5 до 1.5 этой).
    pub vent_speed: f32,
    /// Цена полностью раскрытого рта за тик: кусать впустую невыгодно.
    pub bite_cost: f32,
    /// Усталость мотора: как `fatigue`, но для моторов. Постоянно включённый мотор слабеет.
    pub motor_fatigue: f32,

    // Версия 7.
    /// Наибольшее число клеток в споре: спора уносит копии соседей матери вместе с их типами.
    /// 1 — всегда одна стволовая клетка, и тело каждый раз собирается заново.
    pub spore_size: u32,

    // Версия 8.
    /// Взаимное затенение: если фотосинтетиков в ячейке в k раз больше `light_cap_per_cell`, каждому
    /// достаётся `1 / k^shading` света. 1 — делят поровну; больше — толпа теряет свет и редеет.
    pub shading: f32,

    // Версия 9.
    /// Энергия, которую теряет специализированная клетка при смене типа (уходит в среду). Стволовая
    /// клетка специализируется бесплатно. При 0 молодые клетки мечутся между типами.
    pub retype_cost: f32,
    /// Давка у еды: если едоков в ячейке в k раз больше полутора ртов, каждый всасывает ещё
    /// в `k^eat_crowding` раз меньше. Несъеденное расплывается, и сидеть вплотную невыгодно.
    pub eat_crowding: f32,
    /// Радиус круга, по которому жерло рассыпает пищу, px (гуще к центру). 0 — пятно 3×3 ячейки:
    /// вся еда в одной точке, и едоки сбиваются вокруг неё плотным комом.
    pub vent_spread: f32,
}

/// Сколько байт в сохранении занимают параметры, появившиеся в версиях 5 (4 × f32), 6 (3 × f32), 7 (u32), 8 (f32) и
/// 9 (3 × f32).
pub const V5_PARAMS_BYTES: usize = 16;
pub const V6_PARAMS_BYTES: usize = 12;
pub const V7_PARAMS_BYTES: usize = 4;
pub const V8_PARAMS_BYTES: usize = 4;
pub const V9_PARAMS_BYTES: usize = 12;

/// Скольких последних байт `Params` нет в сохранении версии `version`.
/// `None` — версия слишком старая или неизвестная.
pub fn missing_params_bytes(version: u32) -> Option<usize> {
    match version {
        4 => Some(V5_PARAMS_BYTES + V6_PARAMS_BYTES + V7_PARAMS_BYTES + V8_PARAMS_BYTES + V9_PARAMS_BYTES),
        5 => Some(V6_PARAMS_BYTES + V7_PARAMS_BYTES + V8_PARAMS_BYTES + V9_PARAMS_BYTES),
        6 => Some(V7_PARAMS_BYTES + V8_PARAMS_BYTES + V9_PARAMS_BYTES),
        7 => Some(V8_PARAMS_BYTES + V9_PARAMS_BYTES),
        8 => Some(V9_PARAMS_BYTES),
        9 => Some(0),
        _ => None,
    }
}

macro_rules! scalar_params {
    ($($name:ident),* $(,)?) => {
        impl Params {
            /// Имена параметров, которые можно задать через `set` (кроме массива `type_cost`).
            pub const NAMES: &[&str] = &[$(stringify!($name)),*];

            /// Установить параметр по имени из строки: `set("light_gain", "0.05")`.
            /// `type_cost.N` задаёт цену типа клетки с индексом N.
            pub fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
                if let Some(k) = key.strip_prefix("type_cost.") {
                    let i: usize = k.parse().map_err(|_| format!("плохой индекс в {key}"))?;
                    let slot = self.type_cost.get_mut(i).ok_or_else(|| format!("нет {key}"))?;
                    *slot = value.parse().map_err(|_| format!("{key}: не число: {value}"))?;
                    return Ok(());
                }
                match key {
                    $(stringify!($name) => {
                        self.$name = value.parse().map_err(|_| format!("{key}: не число: {value}"))?;
                        Ok(())
                    })*
                    _ => Err(format!("нет параметра {key}")),
                }
            }

            /// Значение параметра строкой (для отчётов).
            pub fn get(&self, key: &str) -> Option<String> {
                if let Some(k) = key.strip_prefix("type_cost.") {
                    return k.parse::<usize>().ok().and_then(|i| self.type_cost.get(i)).map(|v| v.to_string());
                }
                match key {
                    $(stringify!($name) => Some(self.$name.to_string()),)*
                    _ => None,
                }
            }
        }
    };
}

scalar_params!(
    world_size,
    max_cells,
    min_cells,
    initial_cells,
    repulsion,
    bond_stiffness,
    bond_break_stretch,
    inertia,
    mobility,
    max_speed,
    motor_force,
    brownian,
    max_bonds,
    max_energy,
    base_cost,
    motor_act_cost,
    synapse_cost,
    light_gain,
    light_cap_per_cell,
    absorb_rate,
    mouth_absorb_rate,
    bite,
    bite_efficiency,
    armor_protection,
    size_protection,
    share_rate,
    body_value,
    divide_energy,
    divide_cost,
    divide_cooldown,
    differentiation_age,
    max_age,
    grn_interval,
    struct_interval,
    sensor_range,
    field_res,
    nutrient_regen,
    nutrient_cap,
    nutrient_diffusion,
    light_base,
    light_spots,
    day_length,
    night_light,
    spot_speed,
    nutrient_decay,
    vents,
    vent_rate,
    vent_life,
    tissue_saving,
    detach_chance,
    detach_cost,
    syn_budget,
    fatigue,
    vent_speed,
    bite_cost,
    motor_fatigue,
    spore_size,
    shading,
    retype_cost,
    eat_crowding,
    vent_spread,
);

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
            motor_force: 1.8,
            brownian: 0.05,
            max_bonds: 6,

            max_energy: 3.0,
            base_cost: 0.0035,
            //          Stem   Photo  Mouth  Motor  Sensor Neuron Armor
            type_cost: [0.000, 0.002, 0.004, 0.003, 0.003, 0.002, 0.004],
            motor_act_cost: 0.002,
            synapse_cost: 0.0003,
            // Света мало намеренно: при 0.045 и 1.5 без затенения фотосинтетики забивали мир вплотную,
            // и сидеть было вдвое выгоднее, чем плыть к свету.
            light_gain: 0.03,
            light_cap_per_cell: 1.0,
            absorb_rate: 0.006,
            mouth_absorb_rate: 0.03,
            bite: 0.25,
            bite_efficiency: 0.8,
            armor_protection: 0.85,
            size_protection: 1.0,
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
            // Пища в основном идёт от жерл; ровный фоновый прирост слабый.
            nutrient_regen: 0.0001,
            nutrient_cap: 1.0,
            nutrient_diffusion: 0.5,
            light_base: 0.06,
            light_spots: 5,
            day_length: 6000.0,
            night_light: 0.25,
            spot_speed: 1.0,
            nutrient_decay: 0.0005,
            vents: 8,
            vent_rate: 3.0,
            vent_life: 12_000,

            tissue_saving: 0.4,

            detach_chance: 0.05,
            detach_cost: 0.3,
            syn_budget: 3.0,
            fatigue: 2.5,

            vent_speed: 0.1,
            bite_cost: 0.0,
            motor_fatigue: 0.0,

            spore_size: 4,

            shading: 3.0,

            retype_cost: 0.5,
            eat_crowding: 3.0,
            vent_spread: 150.0,
        }
    }
}
