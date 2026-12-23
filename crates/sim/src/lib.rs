//! Ядро симуляции NeuroGame. Не зависит от Bevy: можно гонять headless (`cargo run -p sim --bin evolve`).

pub mod analysis;
pub mod brain;
pub mod cell;
pub mod field;
pub mod genome;
pub mod grid;
pub mod params;
pub mod plan;
pub mod rng;
pub mod stats;
pub mod walls;
pub mod world;

pub use cell::{Cell, CellRef, Synapse};
pub use genome::{CellType, Genome, NUM_TYPES};
pub use params::Params;
pub use world::World;

pub use glam;
use glam::Vec2;

/// Кратчайший вектор между точками на торе.
#[inline]
pub fn wrap_delta(d: Vec2, world: f32) -> Vec2 {
    // То же, что `d - world * (d / world).round()`, но без медленного округления: зовётся на каждую пару соседей.
    let axis = |d: f32| {
        let a = d.abs();
        if a < world * 0.5 {
            d
        } else if a < world * 1.49 {
            d - world.copysign(d)
        } else {
            d - world * (d / world).round()
        }
    };
    Vec2::new(axis(d.x), axis(d.y))
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small() -> Params {
        Params { world_size: 600.0, initial_cells: 200, min_cells: 50, max_cells: 3000, ..Default::default() }
    }

    #[test]
    fn wrapping_matches_its_definition() {
        let mut rng = rng::Rng::new(1);
        for world in [600.0f32, 3600.0] {
            for k in 0..200_000 {
                let edge = [0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5];
                let d = if k < 7 { edge[k] * world } else { rng.range(-3.0, 3.0) * world };
                assert_eq!(wrap_delta(Vec2::new(d, -d), world).x, d - world * (d / world).round());
            }
        }
    }

    #[test]
    fn runs_and_stays_consistent() {
        let mut w = World::new(small(), 7);
        for _ in 0..1500 {
            w.step();
        }
        let alive = w.cells.iter().filter(|c| c.alive).count();
        assert_eq!(alive, w.alive_count);
        for (i, c) in w.cells.iter().enumerate() {
            if !c.alive {
                continue;
            }
            assert!(c.pos.is_finite() && c.energy.is_finite() && c.act.is_finite());
            for b in &c.bonds {
                let o = &w.cells[b.idx as usize];
                assert!(o.alive, "bond to dead cell");
                assert!(o.bonds.iter().any(|x| x.idx as usize == i), "asymmetric bond");
            }
        }
        // После пересчёта компонент у каждого генома ровно один организм (фрагменты мутируют).
        w.components();
        let mut org_of = std::collections::HashMap::new();
        for c in w.cells.iter().filter(|c| c.alive) {
            let o = *org_of.entry(c.genome).or_insert(c.organism);
            assert_eq!(o, c.organism, "геном {} у двух организмов", c.genome);
        }
        // Счётчики ссылок на геномы сходятся.
        let mut refs = vec![0u32; w.genomes.len()];
        for c in w.cells.iter().filter(|c| c.alive) {
            refs[c.genome as usize] += 1;
        }
        for (gi, slot) in w.genomes.iter().enumerate() {
            match slot {
                Some(s) => assert_eq!(s.refs, refs[gi]),
                None => assert_eq!(refs[gi], 0),
            }
        }
    }

    /// Один seed — один мир: rayon не должен вносить недетерминизм. На этом держатся
    /// воспроизводимость экспериментов и сравнение параметров.
    #[test]
    fn same_seed_same_world() {
        let mut a = World::new(small(), 11);
        let mut b = World::new(small(), 11);
        for _ in 0..800 {
            a.step();
            b.step();
        }
        assert_eq!(a.alive_count, b.alive_count);
        assert_eq!(a.cells.len(), b.cells.len());
        for (x, y) in a.cells.iter().zip(&b.cells) {
            assert_eq!(x.alive, y.alive);
            if x.alive {
                assert_eq!(x.pos, y.pos);
                assert_eq!(x.energy.to_bits(), y.energy.to_bits());
                assert_eq!(x.act.to_bits(), y.act.to_bits());
                assert_eq!(x.syn.len(), y.syn.len());
            }
        }
    }

    /// Энергия мира меняется только через потоки из журнала (`EnergyLedger`).
    #[test]
    fn energy_is_accounted() {
        let mut w = World::new(small(), 5);
        let e0 = w.total_energy();
        let n0 = w.stats.energy.net();
        for _ in 0..1500 {
            w.step();
        }
        let actual = w.total_energy() - e0;
        let expected = w.stats.energy.net() - n0;
        let scale = e0.abs().max(1.0);
        assert!(
            (actual - expected).abs() / scale < 1e-3,
            "изменение энергии {actual:.4} != журнал {expected:.4} ({:?})",
            w.stats.energy
        );
    }

    /// То же с жерлами, распадом пищи и экономией ткани.
    #[test]
    fn energy_is_accounted_with_vents() {
        let mut p = small();
        p.vents = 3;
        p.vent_life = 400;
        p.nutrient_decay = 0.001;
        p.tissue_saving = 0.4;
        p.vent_speed = 0.3;
        p.bite_cost = 0.006;
        let mut w = World::new(p, 21);
        let e0 = w.total_energy();
        let n0 = w.stats.energy.net();
        for _ in 0..1500 {
            w.step();
        }
        assert!(w.stats.energy.vent_in > 0.0 && w.stats.energy.decay_out > 0.0 && !w.chunks.is_empty());
        let actual = w.total_energy() - e0;
        let expected = w.stats.energy.net() - n0;
        assert!((actual - expected).abs() / e0.max(1.0) < 1e-3, "{actual:.4} != {expected:.4}");
    }

    /// Жерло дрейфует примерно с заданной скоростью и не скачет, а при нулевой стоит на месте.
    #[test]
    fn vents_drift() {
        for speed in [0.0, 0.3] {
            let p = Params { vents: 4, vent_life: 100_000, vent_speed: speed, ..small() };
            let mut w = World::new(p, 17);
            w.step();
            let start: Vec<Vec2> = w.vents.iter().map(|v| v.pos).collect();
            let mut path = vec![0.0f32; start.len()];
            for _ in 0..500 {
                let before: Vec<Vec2> = w.vents.iter().map(|v| v.pos).collect();
                w.step();
                for (k, v) in w.vents.iter().enumerate() {
                    path[k] += wrap_delta(v.pos - before[k], w.params.world_size).length();
                }
            }
            for (k, v) in w.vents.iter().enumerate() {
                assert!(path[k] >= 500.0 * speed * 0.49 && path[k] <= 500.0 * speed * 1.51, "{}", path[k]);
                let moved = wrap_delta(v.pos - start[k], w.params.world_size).length();
                assert!(moved >= path[k] * 0.5, "жерло топчется на месте: {moved} из {}", path[k]);
            }
        }
    }

    /// Широкое жерло выдаёт столько же пищи, сколько точечное, но не в одну ячейку.
    #[test]
    fn wide_vents_emit_the_same_food() {
        let mut peaks = Vec::new();
        for spread in [0.0, 150.0] {
            let p = Params {
                vents: 1,
                vent_life: 100_000,
                vent_spread: spread,
                chunk_food: 0.0,
                nutrient_regen: 0.0,
                nutrient_decay: 0.0,
                nutrient_diffusion: 0.0,
                initial_cells: 0,
                min_cells: 0,
                ..small()
            };
            let mut w = World::new(p, 17);
            let before: f32 = w.nutrients.data.iter().sum();
            let old = w.nutrients.data.clone();
            for _ in 0..500 {
                w.step();
            }
            let added = w.nutrients.data.iter().sum::<f32>() - before;
            assert!(added > 0.0 && (added as f64 - w.stats.energy.vent_in).abs() < 0.01 * added as f64);
            peaks.push(w.nutrients.data.iter().zip(&old).map(|(a, b)| a - b).fold(0.0, f32::max) / added);
        }
        assert!(peaks[1] < peaks[0] * 0.2, "{peaks:?}");
    }

    /// Смена профессии стоит энергии: клетка без запаса не переучивается, стволовая — бесплатно.
    #[test]
    fn retyping_is_paid() {
        let mut w = World::new(Params { retype_cost: 10.0, youth: 0, body_plan: 0, ..small() }, 29);
        let mut specialised = 0;
        for _ in 0..600 {
            let before: Vec<_> = w.cells.iter().map(|c| (c.alive, c.ver, c.kind)).collect();
            w.step();
            for (c, &(alive, ver, kind)) in w.cells.iter().zip(&before) {
                if alive && c.alive && c.ver == ver && c.kind != kind {
                    assert_eq!(kind, CellType::Stem, "переучилась в {:?}", c.kind);
                    specialised += 1;
                }
            }
        }
        assert!(specialised > 0);
    }

    #[test]
    fn nutrients_never_negative() {
        let mut w = World::new(small(), 9);
        for _ in 0..1500 {
            w.step();
            assert!(w.nutrients.data.iter().all(|&v| v >= -1e-6), "tick {}", w.tick);
        }
    }

    /// Сохранения версий 4–12 (без последних параметров `Params`) открываются, и мир идёт по прежним законам.
    #[test]
    fn loads_old_saves() {
        for version in 4..world::SAVE_VERSION {
            loads_old_save(version);
        }
    }

    fn loads_old_save(version: u32) {
        let mut w = World::new(small(), 4);
        for _ in 0..200 {
            w.step();
        }
        // Новые законы старым мирам не навязываются.
        if version < 8 {
            w.params.shading = 1.0;
        }
        if version < 9 {
            w.params.retype_cost = 0.0;
            w.params.eat_crowding = 0.0;
            w.params.vent_spread = 0.0;
        }
        w.params.chunk_food = 0.0;
        w.params.armor_skin = 0.0;
        w.chunks.clear();
        if version < 13 {
            w.params.wall_density = 0.0;
            w.params.brain_wires = 0;
            w.params.body_thrust = 0.0;
            w.genomes.iter_mut().flatten().for_each(|s| s.g.brain = brain::Brain::default());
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
        }
        let mut bytes = bincode::serialize(&w).unwrap();
        let end = 4 + bincode::serialized_size(&w.params).unwrap() as usize;
        bytes.drain(end - params::missing_params_bytes(version).unwrap()..end);
        bytes[..4].copy_from_slice(&version.to_le_bytes());
        if version >= 10 {
            let plans: Vec<_> =
                w.genomes.iter().map(|g| g.as_ref().map_or_else(Default::default, |g| g.g.plan.clone())).collect();
            let slots: Vec<u16> = w.cells.iter().map(|c| c.slot).collect();
            bytes.extend(bincode::serialize::<(Vec<plan::Plan>, Vec<u16>)>(&(plans, slots)).unwrap());
        }
        if version >= 13 {
            let brains: Vec<brain::Brain> =
                w.genomes.iter().map(|g| g.as_ref().map_or_else(Default::default, |g| g.g.brain.clone())).collect();
            bytes.extend(bincode::serialize(&(brains, &w.walls)).unwrap());
        }
        let path = std::env::temp_dir().join(format!("neurogame_test_v{version}.world"));
        std::fs::write(&path, bytes).unwrap();
        let mut w2 = World::load(&path).unwrap();
        assert_eq!(w2.version, world::SAVE_VERSION);
        for _ in 0..50 {
            w.step();
            w2.step();
        }
        assert_eq!(w.alive_count, w2.alive_count);
        assert_eq!(w.stats.births, w2.stats.births);
    }

    /// Сумма |весов| входов не превышает бюджет, даже если пластичность тянет веса вверх.
    #[test]
    fn synapses_stay_within_budget() {
        let mut w = World::new(small(), 13);
        // Проход развития меняет веса после нейронного, и до следующего тика они не нормированы,
        // поэтому последний тик — без развития.
        for _ in 0..801 {
            w.step();
        }
        assert!(w.tick % w.params.grn_interval != 0 && w.tick % w.params.struct_interval != 0);
        let tick = w.tick;
        for c in w.cells.iter().filter(|c| c.alive && c.syn.iter().all(|s| s.born < tick)) {
            let total: f32 = c.syn.iter().map(|s| s.w.abs()).sum();
            assert!(total <= w.params.syn_budget * 1.001, "{total}");
        }
    }

    /// Врождённый вес связи соответствует нынешним типам обеих клеток, даже если они сменились
    /// после деления. Пластичность и рост аксонов выключены, чтобы веса не менялись сами.
    /// Споры одиночные: у комочка веса берутся из мутировавшего генома, а тест гены подменяет.
    #[test]
    fn innate_synapses_follow_cell_types() {
        let mut w = World::new(Params { syn_budget: 1e9, spore_size: 1, body_plan: 0, ..small() }, 19);
        let mut mixed = 0;
        for _ in 0..1200 {
            for s in w.genomes.iter_mut().flatten() {
                s.g.plasticity[0] = 0.0;
                s.g.grow_threshold = 1e9;
                for (i, row) in s.g.syn_init.iter_mut().enumerate() {
                    for (j, v) in row.iter_mut().enumerate() {
                        *v = 1.0 + (i * NUM_TYPES + j) as f32 * 0.01;
                    }
                }
            }
            w.step();
            for c in w.cells.iter().filter(|c| c.alive) {
                for s in c.syn.iter().filter(|s| c.is_bonded_to(s.pre)) {
                    let Some(pre) = w.resolve(s.pre) else { continue };
                    let want = 1.0 + (pre.kind as usize * NUM_TYPES + c.kind as usize) as f32 * 0.01;
                    assert_eq!(s.w, want, "{:?} → {:?}", pre.kind, c.kind);
                    mixed += (pre.kind != c.kind) as u32;
                }
            }
        }
        assert!(mixed > 0);
    }

    /// Спора уносит копии соседей матери: те же типы, те же связи, один новый геном на всех.
    #[test]
    fn spores_carry_a_piece_of_the_body() {
        use std::collections::HashMap;
        let mut w = World::new(Params { body_plan: 0, ..small() }, 23);
        let mut clusters = 0;
        let mut mixed = 0;
        for _ in 0..1500 {
            let before = w.stats.spores;
            let known: std::collections::HashSet<u64> = w.genomes.iter().flatten().map(|s| s.g.id).collect();
            w.step();
            if w.stats.spores == before {
                continue;
            }
            let mut newborn: HashMap<u32, Vec<u32>> = HashMap::new();
            for (i, c) in w.cells.iter().enumerate() {
                if c.alive && c.born_tick == w.tick && !known.contains(&w.genome(c.genome).id) {
                    newborn.entry(c.genome).or_default().push(i as u32);
                }
            }
            // Обломок старого тела с двумя новорождёнными — не спора: у споры все клетки новые.
            for (_, cells) in newborn
                .iter()
                .filter(|(g, c)| c.len() > 1 && w.genomes[**g as usize].as_ref().unwrap().refs == c.len() as u32)
            {
                assert!(cells.len() <= w.params.spore_size as usize);
                clusters += 1;
                let first = &w.cells[cells[0] as usize];
                mixed += cells.iter().any(|&i| w.cells[i as usize].kind != first.kind) as u32;
                for &i in cells {
                    let c = &w.cells[i as usize];
                    assert_eq!((c.organism, c.org_size), (first.organism, cells.len() as u32));
                    assert!(!c.bonds.is_empty(), "клетка споры ни с кем не связана");
                    assert!(c.bonds.iter().all(|b| cells.contains(&b.idx)), "связь со старым телом");
                    for s in c.syn.iter().filter(|s| c.is_bonded_to(s.pre)) {
                        let pre = w.resolve(s.pre).unwrap();
                        assert_eq!(s.w, w.genome(c.genome).syn_init[pre.kind as usize][c.kind as usize]);
                    }
                }
            }
        }
        assert!(clusters > 0 && mixed > 0, "комочков {clusters}, из разных клеток {mixed}");

        let mut w = World::new(Params { spore_size: 1, body_plan: 0, ..small() }, 23);
        for _ in 0..300 {
            w.step();
            let single = |c: &&Cell| c.alive && c.want_spore > 0.5;
            for (i, _) in w.cells.iter().enumerate().filter(|(_, c)| single(c)) {
                assert_eq!(w.spore_donors(i).len(), 1);
            }
        }
    }

    /// Одно тело с чертежом в пустом сытом мире.
    fn lone_body(plan: &[(i8, i8, CellType)], world_size: f32) -> World {
        let p = Params {
            world_size,
            initial_cells: 0,
            min_cells: 0,
            plan_mutation: 0.0,
            brain_mutation: 0.0,
            wall_density: 0.0,
            vents: 0,
            chunk_food: 0.0,
            ..small()
        };
        let mut w = World::new(p, 31);
        w.spawn_random();
        w.cells[0].kind = plan[0].2;
        let g = &mut w.genomes[0].as_mut().unwrap().g;
        g.plan = plan::Plan(plan.iter().map(|&(q, r, kind)| plan::Slot { q, r, kind }).collect());
        // Мозг соберётся из генов заново, уже под этот чертёж.
        g.brain = brain::Brain::default();
        g.b2[genome::O_DIVIDE] = 9.0;
        w
    }

    fn feed(w: &mut World, ticks: usize) {
        for _ in 0..ticks {
            w.cells.iter_mut().for_each(|c| c.energy = 2.5);
            w.step();
        }
    }

    const FISH: [(i8, i8, CellType); 7] = [
        (0, 0, CellType::Mouth),
        (-1, 0, CellType::Neuron),
        (0, -1, CellType::Sensor),
        (-1, 1, CellType::Sensor),
        (-2, 0, CellType::Motor),
        (-1, -1, CellType::Armor),
        (-2, 1, CellType::Armor),
    ];

    /// Тело вырастает ровно по чертежу и даёт потомков с таким же телом.
    #[test]
    fn children_repeat_the_body_plan() {
        let mut w = lone_body(&FISH, 600.0);
        feed(&mut w, 900);
        w.components();
        let mut adults = 0;
        for c in w.cells.iter().filter(|c| c.alive) {
            let plan = &w.genome(c.genome).plan.0;
            assert_eq!(plan.len(), FISH.len());
            assert_eq!(c.kind, FISH[c.slot as usize].2);
            assert!(c.org_size as usize <= FISH.len());
            for b in &c.bonds {
                assert!(plan[c.slot as usize].touches(plan[w.cells[b.idx as usize].slot as usize]), "лишняя связь");
            }
            adults += (c.slot == 0 && c.org_size as usize == FISH.len()) as u32;
        }
        assert!(adults >= 3, "взрослых тел {adults}");
    }

    /// Погибшая клетка отрастает на том же месте.
    #[test]
    fn wounds_heal_by_the_plan() {
        let mut w = lone_body(&FISH, 600.0);
        w.params.max_cells = FISH.len();
        feed(&mut w, 600);
        assert_eq!(w.alive_count, FISH.len());
        for wounded in 0..FISH.len() as u16 {
            let i = w.cells.iter().position(|c| c.alive && c.slot == wounded).unwrap();
            w.cells[i].age = w.cells[i].max_age + 1;
            w.step();
            assert_eq!(w.alive_count, FISH.len() - 1);
            feed(&mut w, 100);
            let mut slots: Vec<u16> = w.cells.iter().filter(|c| c.alive).map(|c| c.slot).collect();
            slots.sort();
            assert_eq!(slots, (0..FISH.len() as u16).collect::<Vec<_>>(), "не заросло место {wounded}");
        }
    }

    /// Кровоток: в голоде мотор и глаз, которые сами не едят, живут не меньше рта; энергия при этом сохраняется.
    #[test]
    fn blood_feeds_the_whole_body() {
        let mut spread = [0.0f32; 2];
        for (k, flow) in [0.2, 0.0].into_iter().enumerate() {
            let mut w = lone_body(&FISH, 600.0);
            w.params.max_cells = FISH.len();
            feed(&mut w, 600);
            w.params.blood_flow = flow;
            w.cells.iter_mut().filter(|c| c.alive).for_each(|c| {
                c.energy = if c.kind == CellType::Motor { 0.2 } else { 1.0 };
            });
            for _ in 0..10 {
                w.step();
            }
            let e: Vec<f32> = w.cells.iter().filter(|c| c.alive).map(|c| c.energy).collect();
            assert_eq!(e.len(), FISH.len());
            spread[k] = e.iter().fold(f32::MIN, |a, &b| a.max(b)) - e.iter().fold(f32::MAX, |a, &b| a.min(b));
        }
        assert!(spread[0] < 0.1 && spread[0] < spread[1] * 0.5, "разброс сытости {spread:?}");
    }

    /// Обтекаемость: тот же мотор разгоняет тело сильнее, чем если бы каждая клетка тормозила отдельно.
    #[test]
    fn streamlined_bodies_swim_faster() {
        let mut path = [0.0f32; 2];
        for (k, streamline) in [0.5, 0.0].into_iter().enumerate() {
            let mut w = lone_body(&FISH, 1600.0);
            w.params.max_cells = FISH.len();
            w.params.motor_wobble = 0.0;
            w.params.streamline = streamline;
            // Слабый мотор: иначе оба тела упрутся в предел скорости.
            w.params.motor_force = 2.0;
            w.genomes[0].as_mut().unwrap().g.bias[CellType::Motor as usize] = 2.0;
            feed(&mut w, 600);
            assert_eq!(w.alive_count, FISH.len());
            for _ in 0..200 {
                w.step();
                path[k] += w.cells.iter().filter(|c| c.alive).map(|c| c.vel).sum::<Vec2>().length();
            }
        }
        assert!(path[0] > path[1] * 1.3, "ход с обтекаемостью и без: {path:?}");
    }

    /// Моторы толкают всё тело: два рядом дают ход, а один сбоку разворачивает. Раньше сильный мотор
    /// проваливался внутрь тела, и тело с двумя моторами топталось на месте.
    #[test]
    fn motors_move_and_turn_the_whole_body() {
        use CellType::{Motor, Mouth};
        // Два мотора на корме и один на левом боку у носа.
        const SHIP: [(i8, i8, CellType); 9] = [
            (0, 0, Mouth),
            (1, 0, Mouth),
            (2, 0, Mouth),
            (0, 1, Mouth),
            (1, 1, Mouth),
            (1, -1, Mouth),
            (2, -1, Mouth),
            (-1, 0, Motor),
            (1, 2, Motor),
        ];
        let mut w = lone_body(&SHIP, 1600.0);
        w.params.max_cells = SHIP.len();
        w.params.motor_wobble = 0.0;
        feed(&mut w, 700);
        assert_eq!(w.alive_count, SHIP.len());
        let slot = |w: &World, k: u16| w.cells.iter().position(|c| c.alive && c.slot == k).unwrap();
        let (stern, side, tail, nose) = (slot(&w, 7), slot(&w, 8), slot(&w, 0), slot(&w, 2));
        let run = |w: &mut World, stern_bias: f32, side_bias: f32| {
            let g = &mut w.genomes[0].as_mut().unwrap().g;
            g.brain.wires.clear();
            g.brain.nodes[7].bias = stern_bias;
            g.brain.nodes[8].bias = side_bias;
            w.cells.iter_mut().for_each(|c| c.syn.clear());
            let (mut path, mut turn) = (0.0, 0.0);
            for t in 0..150 {
                let nose_at = |w: &World| wrap_delta(w.cells[nose].pos - w.cells[tail].pos, 1600.0);
                let before = nose_at(w);
                w.cells.iter_mut().for_each(|c| {
                    c.energy = 1.5;
                    c.age = 100;
                });
                w.step();
                if t >= 50 {
                    let v = w.cells.iter().filter(|c| c.alive).map(|c| c.vel).sum::<Vec2>() / SHIP.len() as f32;
                    path += v.dot(nose_at(w).normalize());
                    turn += before.angle_to(nose_at(w));
                }
            }
            (path / 100.0, turn)
        };
        let (speed, _) = run(&mut w, 2.0, 0.0);
        assert!(speed > 0.5, "ход вперёд {speed} px за тик");
        let (_, right) = run(&mut w, 0.0, 2.0);
        let (_, left) = run(&mut w, 0.0, -2.0);
        assert!(right < -0.3 && left > 0.3, "повороты {right} и {left}");
        assert!(w.cells[stern].alive && w.cells[side].alive);
    }

    /// Простейшее зрячее тело (сенсор рядом с мотором) по запаху доплывает до далёкой еды, а без запаха нет.
    #[test]
    fn scent_leads_to_distant_food() {
        const EYE: [(i8, i8, CellType); 4] =
            [(0, 0, CellType::Motor), (1, 0, CellType::Sensor), (0, 1, CellType::Mouth), (1, -1, CellType::Mouth)];
        let mut end = [0.0f32; 2];
        for (k, scent) in [400.0, 0.0].into_iter().enumerate() {
            let mut w = lone_body(&EYE, 1600.0);
            w.params.max_cells = 4;
            w.params.vents = 1;
            w.params.scent_range = scent;
            let g = &mut w.genomes[0].as_mut().unwrap().g;
            g.sensor_tuning = [0.0, 2.0, 0.0, 0.0];
            g.bias = [0.0; NUM_TYPES];
            g.plasticity = [0.0; 5];
            g.syn_init = [[0.0; NUM_TYPES]; NUM_TYPES];
            g.syn_init[CellType::Sensor as usize][CellType::Motor as usize] = 2.5;
            feed(&mut w, 200);
            assert_eq!(w.alive_count, 4);
            w.vents[0].life = 1_000_000;
            w.vents[0].age = 500_000;
            w.params.vent_speed = 0.0;
            // Еда в 500 px прямо по курсу тела; сама она не расплывается, до тела доходит только запах.
            let nose = w.cells.iter().position(|c| c.alive && c.kind == CellType::Sensor).unwrap();
            let size = w.params.world_size;
            let food = (w.cells[nose].pos + w.cells[nose].out_dir * 500.0).rem_euclid(Vec2::splat(size));
            w.vents[0].pos = food;
            end[k] = f32::MAX;
            for _ in 0..1500 {
                w.nutrients.data.fill(0.0);
                w.nutrients.add(food, 5.0);
                w.cells.iter_mut().for_each(|c| {
                    c.energy = 1.5;
                    c.age = 100;
                });
                w.step();
                // Доплыв, тело по инерции проскакивает дальше, поэтому считается самое близкое место.
                end[k] = end[k].min(wrap_delta(w.cells[nose].pos - food, w.params.world_size).length());
            }
        }
        assert!(end[0] < 50.0 && end[1] > 250.0, "до еды осталось: с запахом {:.0}, без {:.0}", end[0], end[1]);
    }

    /// Предок-штурман находит еду в любой стороне, а не только прямо по курсу.
    #[test]
    fn helmsman_finds_food_on_any_side() {
        let (plan, brain) = brain::Brain::helmsman();
        assert!(brain.fits(&plan) && plan.is_connected());
        let mut found = 0;
        for side in 0..6 {
            let slots: Vec<_> = plan.0.iter().map(|s| (s.q, s.r, s.kind)).collect();
            let mut w = lone_body(&slots, 1600.0);
            w.params.max_cells = slots.len();
            let g = &mut w.genomes[0].as_mut().unwrap().g;
            g.brain = brain.clone();
            g.plasticity = [0.0; 5];
            feed(&mut w, 300);
            assert_eq!(w.alive_count, slots.len());
            w.params.vents = 1;
            w.params.vent_speed = 0.0;
            w.step();
            w.vents[0].life = 1_000_000;
            w.vents[0].age = 500_000;
            let start = w.cells.iter().find(|c| c.alive).unwrap().pos;
            let food = (start + Vec2::from_angle(side as f32 * 1.05) * 400.0).rem_euclid(Vec2::splat(1600.0));
            w.vents[0].pos = food;
            for _ in 0..2000 {
                w.nutrients.data.fill(0.0);
                w.nutrients.add(food, 5.0);
                w.cells.iter_mut().for_each(|c| {
                    c.energy = 1.5;
                    c.age = 100;
                });
                w.step();
                if w.cells.iter().any(|c| c.alive && wrap_delta(c.pos - food, 1600.0).length() < 50.0) {
                    found += 1;
                    break;
                }
            }
        }
        assert!(found >= 5, "доплыл {found} раз из 6");
    }

    /// Любая цепочка мутаций оставляет чертёж связным, без наложений и в пределах размера.
    #[test]
    fn mutated_plans_stay_valid() {
        let mut rng = rng::Rng::new(5);
        let mut largest = 0;
        for _ in 0..200 {
            let mut p = plan::Plan::random(&mut rng, 20, false);
            for _ in 0..200 {
                p.mutate(&mut rng, 20, false);
                assert!(!p.0.is_empty() && p.0.len() <= 20 && p.is_connected());
                assert!(p.0.iter().enumerate().all(|(k, s)| p.at(s.q, s.r) == Some(k) && s.kind != CellType::Stem));
                largest = largest.max(p.0.len());
            }
        }
        assert!(largest >= 12, "чертежи не растут: {largest}");
    }

    /// С законом `armor_skin` броня в чертеже всегда снаружи, сколько бы тело ни росло, и при этом не исчезает.
    #[test]
    fn armor_stays_outside() {
        use plan::{Plan, Slot};
        let mut rng = rng::Rng::new(8);
        let (mut plates, mut inner) = (0, 0);
        for _ in 0..100 {
            let mut p = Plan::random(&mut rng, 30, true);
            for _ in 0..300 {
                p.mutate(&mut rng, 30, true);
                assert!(p.is_connected() && p.buried_armor() == 0, "{p:?}");
                assert!(p.0.iter().enumerate().all(|(k, s)| p.at(s.q, s.r) == Some(k)));
            }
            plates += p.0.iter().filter(|s| s.kind == CellType::Armor).count();
            inner += p.open_sides().iter().filter(|&&n| n == 0).count();
        }
        assert!(plates > 200 && inner > 50, "брони {plates}, внутренних клеток {inner}");
        // Полость внутри кольца — не наружу: плита кольца видна только с внешней стороны.
        let ring = [(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)];
        let ring = Plan(ring.map(|(q, r)| Slot { q, r, kind: CellType::Photo }).to_vec());
        assert_eq!(ring.open_sides(), [3; 6]);
    }

    /// Плита прикрывает соседа с той стороны, где стоит, а со спины он голый.
    #[test]
    fn armor_covers_only_its_side() {
        let mut w = lone_body(&[(0, 0, CellType::Photo), (1, 0, CellType::Armor)], 600.0);
        w.params.max_cells = 2;
        feed(&mut w, 200);
        assert_eq!(w.alive_count, 2);
        let find = |w: &World, k| w.cells.iter().position(|c| c.alive && c.kind == k).unwrap();
        let (soft, plate) = (find(&w, CellType::Photo), find(&w, CellType::Armor));
        let side = wrap_delta(w.cells[plate].pos - w.cells[soft].pos, 600.0);
        w.spawn_random();
        let hunter = (0..w.cells.len()).find(|&i| w.cells[i].alive && i != soft && i != plate).unwrap();
        let p = w.params.clone();
        let mut bite = |from: Vec2| {
            w.cells[soft].energy = 2.0;
            w.cells[hunter].pos = (w.cells[soft].pos + from).rem_euclid(Vec2::splat(600.0));
            w.apply_bite(hunter, soft, 0.1, &p);
            2.0 - w.cells[soft].energy
        };
        let (front, back) = (bite(side), bite(-side));
        assert!(front < back * 0.8 && back > 0.0, "спереди {front}, сзади {back}");
        // Рот касается обеих клеток, мягкая сытнее, но зубы упираются в плиту.
        w.params.blood_flow = 0.0;
        w.params.share_rate = 0.0;
        let gi = w.cells[hunter].genome as usize;
        w.genomes[gi].as_mut().unwrap().g.brain.nodes.iter_mut().for_each(|n| n.bias = 3.0);
        w.cells[hunter].kind = CellType::Mouth;
        for (skin, victim) in [(1.0, plate), (0.0, soft)] {
            w.params.armor_skin = skin;
            w.cells[soft].energy = 2.5;
            w.cells[plate].energy = 1.0;
            let side = wrap_delta(w.cells[plate].pos - w.cells[soft].pos, 600.0);
            let between = w.cells[soft].pos + side * 0.5 + side.perp().normalize() * 6.0;
            w.cells[hunter].pos = between.rem_euclid(Vec2::splat(600.0));
            w.cells[hunter].energy = 1.0;
            w.step();
            let lost = [2.5 - w.cells[soft].energy, 1.0 - w.cells[plate].energy];
            let bitten = if lost[0] > lost[1] { soft } else { plate };
            assert_eq!(bitten, victim, "потеряли {lost:?}");
        }
    }

    /// Кусок еды летит, останавливается и достаётся рту, который его касается, а не глазу рядом.
    #[test]
    fn mouths_eat_chunks() {
        let mut w = lone_body(&[(0, 0, CellType::Mouth)], 1600.0);
        w.params.max_cells = 1;
        w.params.nutrient_regen = 0.0;
        w.nutrients.data.fill(0.0);
        let far = Vec2::new(200.0, 200.0);
        let mouth = Vec2::new(1000.0, 1000.0);
        w.cells[0].pos = mouth;
        w.cells[0].energy = 1.0;
        w.chunks = vec![
            field::Chunk { pos: mouth, vel: Vec2::ZERO, food: 40.0 },
            field::Chunk { pos: far, vel: Vec2::X * 6.0, food: 40.0 },
        ];
        for _ in 0..15 {
            w.step();
        }
        assert!(w.cells[0].energy > 2.0, "рот наелся до {}", w.cells[0].energy);
        assert!(w.chunks[0].food < w.chunks[1].food - 1.0 && w.chunks[1].food > 39.0);
        for _ in 0..500 {
            w.step();
        }
        let flown = (w.chunks.iter().find(|c| c.pos.y == 200.0).unwrap().pos - far).length();
        assert!(flown > 280.0 && flown < 305.0, "пролетел {flown}");
    }

    /// У стены потомство рождается целиком по одну сторону камня с родителем.
    #[test]
    fn spores_are_not_born_through_walls() {
        let mut born = 0;
        for turn in 0..8 {
            let mut w = lone_body(&FISH, 600.0);
            w.params.max_cells = FISH.len();
            w.params.max_age = 1_000_000;
            feed(&mut w, 600);
            // Стена поперёк всего мира вплотную к телу и вторая — на другой стороне тора, чтобы не обойти.
            let angle = Vec2::from_angle(turn as f32 * 0.8);
            let first = w.cells[0].pos;
            for c in w.cells.iter_mut().filter(|c| c.alive) {
                c.pos = Vec2::splat(300.0) + angle.rotate(wrap_delta(c.pos - first, 600.0));
                c.vel = Vec2::ZERO;
            }
            let low = w.cells.iter().filter(|c| c.alive).map(|c| c.pos.y).fold(f32::MAX, f32::min);
            let wall = |y: f32| walls::Wall { a: Vec2::new(0.0, y), b: Vec2::new(599.0, y) };
            let floor = low - 6.0 - walls::WALL_RADIUS;
            let p = w.params.clone();
            w.walls.set(vec![wall(floor), wall(floor + 300.0)], &p);
            w.params.max_cells = FISH.len() * 3;
            for _ in 0..200 {
                w.cells.iter_mut().for_each(|c| c.energy = 2.9);
                w.step();
                for c in w.cells.iter().filter(|c| c.alive) {
                    let above = wrap_delta(c.pos - Vec2::new(c.pos.x, floor), 600.0).y;
                    assert!(above > 0.0 && w.walls.distance(c.pos) > 0.0, "клетка за стеной: {above}");
                }
            }
            born += w.stats.spores;
        }
        assert!(born >= 8, "потомков {born}");
    }

    /// Мир прежних законов, которому включили чертежи: они снимаются с живых тел.
    #[test]
    fn old_bodies_get_a_plan() {
        let mut w = World::new(Params { body_plan: 0, ..small() }, 7);
        for _ in 0..600 {
            w.step();
        }
        assert!(w.genomes.iter().flatten().all(|s| s.g.plan.0.is_empty()));
        w.params.body_plan = 12;
        while w.tick % w.params.grn_interval != 0 || w.tick < 604 {
            w.step();
        }
        let mut multi = 0;
        for c in w.cells.iter().filter(|c| c.alive) {
            let plan = &w.genome(c.genome).plan;
            assert!(!plan.0.is_empty() && plan.0.len() <= 12 && plan.is_connected());
            if c.slot != plan::NO_SLOT {
                assert_eq!(plan.0[c.slot as usize].kind, c.kind);
                multi += (c.slot > 0) as u32;
            }
        }
        assert!(multi > 0);
        for _ in 0..600 {
            w.step();
        }
        assert!(w.alive_count > 0);
    }

    /// Любая цепочка мутаций тела и мозга оставляет мозг годным: свои настройки у каждого места,
    /// связи только между нервными клетками, без повторов и сверх предела.
    #[test]
    fn mutated_brains_fit_the_body() {
        let mut rng = rng::Rng::new(6);
        let mut most = 0;
        for id in 0..100 {
            let mut g = Genome::random(&mut rng, id);
            g.plan = plan::Plan::random(&mut rng, 25, true);
            g.brain = brain::Brain::from_genome(&g);
            for _ in 0..300 {
                if rng.chance(0.5) {
                    let old = g.plan.clone();
                    g.plan.mutate(&mut rng, 25, true);
                    g.brain.follow(&old, &g.plan, &mut rng);
                }
                g.brain.mutate(&g.plan, &mut rng, 60);
                assert!(g.brain.fits(&g.plan));
                let mut seen = std::collections::HashSet::new();
                for x in &g.brain.wires {
                    let kind = |k: u16| g.plan.0[k as usize].kind;
                    assert!(kind(x.from).is_neural() && kind(x.to).is_neural() && x.from != x.to && x.w.is_finite());
                    assert!(seen.insert((x.from, x.to)), "двойная связь");
                    assert!(g.brain.wires.iter().filter(|y| y.to == x.to).count() <= brain::MAX_INPUTS);
                }
                most = most.max(g.brain.wires.len());
            }
        }
        assert!(most >= 15, "мозги не растут: {most}");
    }

    /// Связи живого тела — ровно те, что в генах: и у выросшего из одной клетки, и у зажившего, и у детей.
    #[test]
    fn bodies_are_wired_by_the_genes() {
        let mut w = lone_body(&FISH, 600.0);
        w.params.syn_budget = 1e9;
        let g = &mut w.genomes[0].as_mut().unwrap().g;
        g.plasticity[0] = 0.0;
        g.brain = brain::Brain::from_genome(g);
        g.brain.wires.clear();
        // Глаз → нейрон → мотор и ещё один глаз прямо на мотор через всё тело.
        for (from, to, w) in [(2, 1, 1.5), (1, 4, -0.7), (3, 4, 0.9)] {
            g.brain.wires.push(brain::Wire { from, to, w });
        }
        feed(&mut w, 900);
        w.components();
        let mut adults = 0;
        for i in 0..w.cells.len() {
            let c = &w.cells[i];
            if !c.alive || c.org_size as usize != FISH.len() {
                continue;
            }
            let mut have: Vec<(u16, f32)> = c.syn.iter().map(|s| (w.resolve(s.pre).unwrap().slot, s.w)).collect();
            have.sort_by(|a, b| a.0.cmp(&b.0));
            let want: Vec<(u16, f32)> =
                [(1, 4, -0.7), (2, 1, 1.5), (3, 4, 0.9)].iter().filter(|x| x.1 == c.slot).map(|x| (x.0, x.2)).collect();
            // Дети могут учиться (гены пластичности мутируют), и веса у них уплывают; у основателя они точные.
            let founder = w.genome(c.genome).generation == 0;
            let same = |a: &(u16, f32), b: &(u16, f32)| a.0 == b.0 && (!founder || a.1 == b.1);
            assert!(have.len() == want.len() && have.iter().zip(&want).all(|(a, b)| same(a, b)), "{have:?} {want:?}");
            adults += (c.slot == 0) as u32;
        }
        assert!(adults >= 3, "взрослых тел {adults}");
    }

    /// Стена держит плывущее тело, глаз видит её заранее, а рядом с краем карты всё работает так же.
    #[test]
    fn walls_stop_swimmers_and_are_seen() {
        for x in [300.0, 4.0] {
            let mut w = lone_body(&FISH, 600.0);
            w.params.max_cells = FISH.len();
            w.params.motor_wobble = 0.0;
            let g = &mut w.genomes[0].as_mut().unwrap().g;
            g.bias[CellType::Motor as usize] = 2.0;
            g.syn_init = [[0.0; NUM_TYPES]; NUM_TYPES];
            feed(&mut w, 600);
            // Кольцо стен вокруг тела: за тысячу тиков оно в любую сторону упрётся.
            let centre = Vec2::new(x, 300.0);
            let shift = centre - w.cells.iter().find(|c| c.alive && c.slot == 0).unwrap().pos;
            w.cells.iter_mut().for_each(|c| c.pos = (c.pos + shift).rem_euclid(Vec2::splat(600.0)));
            let corner = |k: i32| centre + Vec2::from_angle(k as f32 * std::f32::consts::TAU / 6.0) * 150.0;
            let ring = (0..6).map(|k| walls::Wall { a: corner(k), b: corner(k + 1) }).collect();
            let p = w.params.clone();
            w.walls.set(ring, &p);
            assert!(w.walls.ahead(centre, Vec2::X, 80.0) == 0.0);
            let near = w.walls.ahead(centre + Vec2::Y * 70.0, Vec2::Y, 80.0);
            assert!(near > 0.2 && near < 0.6, "стена в 50 px: {near}");
            assert!(w.walls.ahead(centre + Vec2::Y * 70.0, -Vec2::Y, 80.0) == 0.0);
            let mut farthest = 0.0f32;
            for _ in 0..1000 {
                w.cells.iter_mut().for_each(|c| {
                    c.energy = 1.5;
                    c.age = 100;
                });
                w.step();
                for c in w.cells.iter().filter(|c| c.alive) {
                    assert!(w.walls.distance(c.pos) > c.radius() - 3.0, "клетка в стене");
                    farthest = farthest.max(wrap_delta(c.pos - centre, 600.0).length());
                }
            }
            assert!(farthest > 80.0 && farthest < 150.0, "дошло до {farthest}");
        }
    }

    #[test]
    fn save_load_roundtrip() {
        let mut w = World::new(small(), 3);
        for _ in 0..200 {
            w.step();
        }
        let path = std::env::temp_dir().join("neurogame_test.world");
        w.save(&path).unwrap();
        let mut w2 = World::load(&path).unwrap();
        assert!(w.cells.iter().zip(&w2.cells).all(|(a, b)| a.slot == b.slot));
        assert!(!w.walls.is_empty() && w.walls.list == w2.walls.list);
        assert!(!w.chunks.is_empty() && w.chunks == w2.chunks);
        for (a, b) in w.genomes.iter().zip(&w2.genomes) {
            assert_eq!(a.as_ref().map(|g| &g.g.plan), b.as_ref().map(|g| &g.g.plan));
            assert_eq!(a.as_ref().map(|g| &g.g.brain), b.as_ref().map(|g| &g.g.brain));
        }
        for _ in 0..50 {
            w.step();
            w2.step();
        }
        assert_eq!(w.alive_count, w2.alive_count);
        assert_eq!(w.tick, w2.tick);
    }
}
