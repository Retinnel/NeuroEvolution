//! Headless-эволюция без графики: максимальная скорость, эксперименты с параметрами.
//!
//! cargo run -p sim --release --bin evolve -- --ticks 200000 --save saves/run1.world
//! cargo run -p sim --release --bin evolve -- --load saves/run1.world --ticks 100000 --save saves/run1.world
//!
//! Эксперимент: несколько seed'ов параллельно, переопределённые параметры, CSV и итоговая таблица:
//! cargo run -p sim --release --bin evolve -- --seeds 1..4 --ticks 100000 --set light_gain=0.05 \
//!     --set type_cost.1=0.003 --label brighter --csv runs/exp.csv
//!
//! `--seed random` — случайный мир (номер печатается, чтобы его можно было повторить).
//! `--save` для нескольких seed'ов: `{seed}` в пути заменяется на номер (иначе добавляется `.seedN`).
//! `--params` — список параметров и значений по умолчанию.

use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::sync::Mutex;
use std::time::Instant;

use sim::stats::Sample;
use sim::{CellType, Params, World};

struct Args {
    ticks: u64,
    seeds: Vec<u64>,
    report: u64,
    save: Option<String>,
    load: Option<String>,
    autosave: u64,
    sets: Vec<(String, String)>,
    csv: Option<String>,
    label: String,
}

fn parse_seeds(s: &str) -> Vec<u64> {
    if let Some((a, b)) = s.split_once("..") {
        let (a, b): (u64, u64) = (a.parse().expect("--seeds a..b"), b.parse().expect("--seeds a..b"));
        (a..b).collect()
    } else {
        s.split(',').map(|x| x.trim().parse().expect("--seeds 1,2,3")).collect()
    }
}

fn parse_args() -> Args {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut a = Args {
        ticks: 50_000,
        seeds: vec![1],
        report: 2_000,
        save: None,
        load: None,
        autosave: 50_000,
        sets: Vec::new(),
        csv: None,
        label: String::new(),
    };
    let mut i = 0;
    while i < raw.len() {
        let key = raw[i].as_str();
        let val = || raw.get(i + 1).cloned().unwrap_or_else(|| panic!("{key}: нужно значение"));
        match key {
            "--params" => {
                let p = Params::default();
                for n in Params::NAMES {
                    println!("{n} = {}", p.get(n).unwrap());
                }
                println!(
                    "type_cost.N (N: 0 Stem, 1 Photo, 2 Mouth, 3 Motor, 4 Sensor, 5 Neuron, 6 Armor) = {:?}",
                    p.type_cost
                );
                std::process::exit(0);
            }
            "--ticks" => a.ticks = val().parse().expect("--ticks"),
            "--seed" => {
                let v = val();
                let seed = if v == "random" { sim::rng::random_seed() } else { v.parse().expect("--seed") };
                println!("seed {seed}");
                a.seeds = vec![seed];
            }
            "--seeds" => a.seeds = parse_seeds(&val()),
            "--report" => a.report = val().parse().expect("--report"),
            "--save" => a.save = Some(val()),
            "--load" => a.load = Some(val()),
            "--autosave" => a.autosave = val().parse().expect("--autosave"),
            "--csv" => a.csv = Some(val()),
            "--label" => a.label = val(),
            "--set" => {
                let v = val();
                let (k, x) = v.split_once('=').expect("--set имя=значение");
                a.sets.push((k.to_string(), x.to_string()));
            }
            other => panic!("неизвестный аргумент {other}"),
        }
        i += if key == "--params" { 1 } else { 2 };
    }
    if a.load.is_some() && a.seeds.len() > 1 {
        panic!("--load работает с одним миром");
    }
    a
}

fn save_path(template: &str, seed: u64, many: bool) -> String {
    if template.contains("{seed}") {
        template.replace("{seed}", &seed.to_string())
    } else if many {
        format!("{template}.seed{seed}")
    } else {
        template.to_string()
    }
}

const CSV_HEADER: &str = "label,seed,tick,cells,organisms,multicell,max_size,mean_multi_size,neural_fraction,\
synapses,genomes,max_generation,mean_generation,arc_orgs,arc_neuron_orgs,arc_max_size,arc_max_neurons,\
arc_motor_fluct,energy_total,energy_cells,stem,photo,mouth,motor,sensor,neuron,armor";

fn csv_row(label: &str, seed: u64, s: &Sample) -> String {
    let t = &s.types;
    format!(
        "{label},{seed},{},{},{},{},{},{:.3},{:.4},{},{},{},{:.2},{},{},{},{},{:.5},{:.1},{:.1},{},{},{},{},{},{},{}",
        s.tick,
        s.cells,
        s.organisms,
        s.multicell,
        s.max_size,
        s.mean_multi_size,
        s.neural_fraction,
        s.synapses,
        s.genomes,
        s.max_generation,
        s.mean_generation,
        s.arc_orgs,
        s.arc_neuron_orgs,
        s.arc_max_size,
        s.arc_max_neurons,
        s.arc_motor_fluct,
        s.energy_total,
        s.energy_cells,
        t[0],
        t[1],
        t[2],
        t[3],
        t[4],
        t[5],
        t[6]
    )
}

fn open_csv(path: &str) -> BufWriter<File> {
    let exists = std::path::Path::new(path).exists();
    if let Some(dir) = std::path::Path::new(path).parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let f = OpenOptions::new().create(true).append(true).open(path).expect("не открыть csv");
    let mut w = BufWriter::new(f);
    if !exists {
        writeln!(w, "{CSV_HEADER}").unwrap();
    }
    w
}

/// Итог прогона: средние по второй половине сэмплов (первая — разгон).
struct Summary {
    seed: u64,
    tick: u64,
    cells: f32,
    cells_cv: f32,
    /// Доля клеток, живущих в многоклеточных.
    in_multi: f32,
    multicell: f32,
    mean_sz: f32,
    max_sz: f32,
    neural: f32,
    sensors: f32,
    motors: f32,
    arc: f32,
    arc_neuron: f32,
    arc_neurons_max: f32,
    fluct: f32,
    generation: f32,
}

fn summarize(seed: u64, w: &World) -> Summary {
    let all = &w.stats.samples;
    let tail = &all[all.len() / 2..];
    let n = tail.len().max(1) as f32;
    let avg = |f: &dyn Fn(&Sample) -> f32| tail.iter().map(f).sum::<f32>() / n;
    let cells = avg(&|s| s.cells as f32);
    let var = tail.iter().map(|s| (s.cells as f32 - cells).powi(2)).sum::<f32>() / n;
    Summary {
        seed,
        tick: w.tick,
        cells,
        cells_cv: var.sqrt() / cells.max(1.0),
        in_multi: avg(&|s| s.multicell as f32 * s.mean_multi_size / s.cells.max(1) as f32),
        multicell: avg(&|s| s.multicell as f32),
        mean_sz: avg(&|s| s.mean_multi_size),
        max_sz: avg(&|s| s.max_size as f32),
        neural: avg(&|s| s.neural_fraction),
        sensors: avg(&|s| s.types[CellType::Sensor as usize] as f32),
        motors: avg(&|s| s.types[CellType::Motor as usize] as f32),
        arc: avg(&|s| s.arc_orgs as f32),
        arc_neuron: avg(&|s| s.arc_neuron_orgs as f32),
        arc_neurons_max: avg(&|s| s.arc_max_neurons as f32),
        fluct: avg(&|s| s.arc_motor_fluct),
        generation: all.last().map(|s| s.mean_generation).unwrap_or(0.0),
    }
}

fn print_summary(label: &str, rows: &[Summary]) {
    println!();
    println!(
        "=== итог{} (средние по второй половине прогона) ===",
        if label.is_empty() { String::new() } else { format!(" [{label}]") }
    );
    println!(
        "{:>6} {:>8} {:>7} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>7} {:>7} {:>7} {:>6}",
        "seed",
        "tick",
        "cells",
        "cellCV",
        "inMul",
        "multi",
        "meansz",
        "maxsz",
        "neural",
        "sens",
        "motor",
        "arcs",
        "arcsN",
        "maxNeur",
        "mfluct",
        "gen"
    );
    let line = |name: String, s: &Summary| {
        println!(
            "{:>6} {:>8} {:>7.0} {:>6.2} {:>6.3} {:>6.0} {:>6.1} {:>6.0} {:>6.3} {:>6.0} {:>6.0} {:>6.1} {:>7.1} {:>7.1} {:>7.4} {:>6.1}",
            name,
            s.tick,
            s.cells,
            s.cells_cv,
            s.in_multi,
            s.multicell,
            s.mean_sz,
            s.max_sz,
            s.neural,
            s.sensors,
            s.motors,
            s.arc,
            s.arc_neuron,
            s.arc_neurons_max,
            s.fluct,
            s.generation
        )
    };
    for s in rows {
        line(s.seed.to_string(), s);
    }
    if rows.len() > 1 {
        let k = rows.len() as f32;
        let m = |f: &dyn Fn(&Summary) -> f32| rows.iter().map(f).sum::<f32>() / k;
        let mean = Summary {
            seed: 0,
            tick: rows[0].tick,
            cells: m(&|s| s.cells),
            cells_cv: m(&|s| s.cells_cv),
            in_multi: m(&|s| s.in_multi),
            multicell: m(&|s| s.multicell),
            mean_sz: m(&|s| s.mean_sz),
            max_sz: m(&|s| s.max_sz),
            neural: m(&|s| s.neural),
            sensors: m(&|s| s.sensors),
            motors: m(&|s| s.motors),
            arc: m(&|s| s.arc),
            arc_neuron: m(&|s| s.arc_neuron),
            arc_neurons_max: m(&|s| s.arc_neurons_max),
            fluct: m(&|s| s.fluct),
            generation: m(&|s| s.generation),
        };
        line("mean".into(), &mean);
    }
}

fn run(seed: u64, a: &Args, many: bool, csv: Option<&Mutex<BufWriter<File>>>) -> Summary {
    let mut world = match &a.load {
        Some(path) => {
            println!("loading {path}");
            World::load(path).expect("load failed")
        }
        None => {
            let mut p = Params::default();
            for (k, v) in &a.sets {
                p.set(k, v).unwrap_or_else(|e| panic!("{e}"));
            }
            World::new(p, seed)
        }
    };
    if a.load.is_some() {
        for (k, v) in &a.sets {
            world.params.set(k, v).unwrap_or_else(|e| panic!("{e}"));
        }
    }
    let save = a.save.as_ref().map(|t| save_path(t, seed, many));
    let tag = if many { format!("[{seed}] ") } else { String::new() };

    let start_tick = world.tick;
    let mut t0 = Instant::now();
    let mut last = world.tick;
    let mut last_csv_tick = world.stats.samples.last().map(|s| s.tick).unwrap_or(0);
    while world.tick < start_tick + a.ticks {
        world.step();
        if let (Some(csv), Some(s)) = (csv, world.stats.samples.last()) {
            if s.tick > last_csv_tick {
                last_csv_tick = s.tick;
                writeln!(csv.lock().unwrap(), "{}", csv_row(&a.label, seed, s)).unwrap();
            }
        }
        if world.tick % a.report == 0 {
            let dt = t0.elapsed().as_secs_f32();
            let tps = (world.tick - last) as f32 / dt.max(1e-6);
            t0 = Instant::now();
            last = world.tick;
            print_line(&tag, &world, tps, !many);
            if let Some(csv) = csv {
                csv.lock().unwrap().flush().unwrap();
            }
        }
        if let Some(path) = &save {
            if world.tick % a.autosave == 0 {
                world.save(path).expect("save failed");
            }
        }
    }
    if let Some(path) = &save {
        world.save(path).expect("save failed");
        println!("{tag}saved {path}");
    }
    summarize(seed, &world)
}

fn main() {
    let a = parse_args();
    let csv = a.csv.as_deref().map(|p| Mutex::new(open_csv(p)));
    if !a.sets.is_empty() {
        let s: Vec<String> = a.sets.iter().map(|(k, v)| format!("{k}={v}")).collect();
        println!("параметры: {}", s.join(" "));
    }
    let many = a.seeds.len() > 1;
    let mut rows: Vec<Summary> = if many {
        // Миры независимы — гоняем параллельно; внутри каждого rayon всё равно делит ядра.
        std::thread::scope(|sc| {
            let hs: Vec<_> = a
                .seeds
                .iter()
                .map(|&seed| {
                    let (a, csv) = (&a, csv.as_ref());
                    sc.spawn(move || run(seed, a, true, csv))
                })
                .collect();
            hs.into_iter().map(|h| h.join().expect("прогон упал")).collect()
        })
    } else {
        vec![run(a.seeds[0], &a, false, csv.as_ref())]
    };
    if let Some(csv) = &csv {
        csv.lock().unwrap().flush().unwrap();
    }
    rows.sort_by_key(|s| s.seed);
    print_summary(&a.label, &rows);
}

fn print_line(tag: &str, w: &World, tps: f32, timings: bool) {
    let s = w.stats.samples.last().cloned().unwrap_or_default();
    println!(
        "{tag}t={:>8} cells={:>6} orgs={:>5} multi={:>5} maxsz={:>4} meansz={:>5.1} neural={:>4.2} arcs={:>3}/{:<3} maxN={:>3} syn={:>6} gen={:>5.1} | St{} Ph{} Mo{} Mt{} Se{} Ne{} Ar{} | {:>5.0} t/s",
        w.tick,
        s.cells,
        s.organisms,
        s.multicell,
        s.max_size,
        s.mean_multi_size,
        s.neural_fraction,
        s.arc_orgs,
        s.arc_neuron_orgs,
        s.arc_max_neurons,
        s.synapses,
        s.mean_generation,
        s.types[0],
        s.types[1],
        s.types[2],
        s.types[3],
        s.types[4],
        s.types[5],
        s.types[6],
        tps
    );
    if timings {
        let t: Vec<String> =
            sim::world::PASS_NAMES.iter().zip(w.timings.ms.iter()).map(|(n, v)| format!("{n}={v:.2}")).collect();
        println!("   ms/tick: {}", t.join(" "));
    }
}
