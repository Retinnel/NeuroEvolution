//! Headless-эволюция без графики: максимальная скорость, сохранение мира в файл.
//!
//! cargo run -p sim --release --bin evolve -- --ticks 200000 --save saves/run1.world
//! cargo run -p sim --release --bin evolve -- --load saves/run1.world --ticks 100000 --save saves/run1.world

use std::time::Instant;

use sim::{CellType, Params, World};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let ticks: u64 = get("--ticks").and_then(|s| s.parse().ok()).unwrap_or(50_000);
    let seed: u64 = get("--seed").and_then(|s| s.parse().ok()).unwrap_or(1);
    let report: u64 = get("--report").and_then(|s| s.parse().ok()).unwrap_or(2_000);
    let save = get("--save");
    let autosave: u64 = get("--autosave").and_then(|s| s.parse().ok()).unwrap_or(50_000);

    let mut world = match get("--load") {
        Some(path) => {
            println!("loading {path}");
            World::load(&path).expect("load failed")
        }
        None => World::new(Params::default(), seed),
    };

    let start_tick = world.tick;
    let mut t0 = Instant::now();
    let mut last = world.tick;
    while world.tick < start_tick + ticks {
        world.step();
        if world.tick % report == 0 {
            let dt = t0.elapsed().as_secs_f32();
            let tps = (world.tick - last) as f32 / dt.max(1e-6);
            t0 = Instant::now();
            last = world.tick;
            print_line(&world, tps);
        }
        if let Some(path) = &save {
            if world.tick % autosave == 0 {
                world.save(path).expect("save failed");
            }
        }
    }
    if let Some(path) = &save {
        world.save(path).expect("save failed");
        println!("saved {path}");
    }
}

fn print_line(w: &World, tps: f32) {
    let s = w.stats.samples.last().cloned().unwrap_or_default();
    let _ = CellType::ALL;
    println!(
        "t={:>8} cells={:>6} orgs={:>5} multi={:>5} maxsz={:>4} meansz={:>5.1} neural={:>4.2} syn={:>6} gen max/mean={:>4}/{:>5.1} | St{} Ph{} Mo{} Mt{} Se{} Ne{} Ar{} | grown {} pruned {} | {:>6.0} t/s",
        w.tick,
        s.cells,
        s.organisms,
        s.multicell,
        s.max_size,
        s.mean_multi_size,
        s.neural_fraction,
        s.synapses,
        s.max_generation,
        s.mean_generation,
        s.types[0],
        s.types[1],
        s.types[2],
        s.types[3],
        s.types[4],
        s.types[5],
        s.types[6],
        w.stats.syn_grown,
        w.stats.syn_pruned,
        tps
    );
    let t: Vec<String> = sim::world::PASS_NAMES
        .iter()
        .zip(w.timings.ms.iter())
        .map(|(n, v)| format!("{n}={v:.2}"))
        .collect();
    println!("   ms/tick: {}", t.join(" "));
}
