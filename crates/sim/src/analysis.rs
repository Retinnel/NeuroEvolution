//! Анализ нервных систем: есть ли у организма рабочие цепочки сенсор → … → мотор/рот.
//!
//! «Дуга» — направленный путь по синапсам (|w| ≥ `min_w`) внутри одного организма от сенсора
//! до эффектора (мотор или рот). Рефлекторная дуга может идти напрямую, «настоящая» — хотя бы
//! через один интернейрон. Это главная метрика того, что эволюция строит мозг, а не просто ткань.

use crate::genome::CellType;
use crate::world::World;

/// Синапсы слабее этого порога не считаются проводящими.
pub const ARC_MIN_W: f32 = 0.1;

pub struct Arcs {
    /// Клетка достижима от какого-нибудь сенсора своего организма.
    pub from_sensor: Vec<bool>,
    /// Клетка достижима от сенсора по пути, проходящему через нейрон.
    pub via_neuron: Vec<bool>,
}

impl Arcs {
    /// Клетка — эффектор, до которого дошёл сигнал от сенсора.
    pub fn effector_reached(&self, w: &World, i: usize) -> bool {
        self.from_sensor[i] && is_effector(w.cells[i].kind)
    }

    pub fn effector_via_neuron(&self, w: &World, i: usize) -> bool {
        self.via_neuron[i] && is_effector(w.cells[i].kind)
    }
}

pub fn is_effector(k: CellType) -> bool {
    matches!(k, CellType::Motor | CellType::Mouth)
}

/// Прямой граф синапсов pre → post в формате CSR (синапсы хранятся у постсинаптической клетки).
fn forward_graph(w: &World, min_w: f32) -> (Vec<u32>, Vec<u32>) {
    let n = w.cells.len();
    let valid = |post: &crate::Cell, s: &crate::Synapse| {
        let pre = &w.cells[s.pre.idx as usize];
        pre.alive && pre.ver == s.pre.ver && pre.organism == post.organism && s.w.abs() >= min_w
    };
    let mut deg = vec![0u32; n + 1];
    for c in w.cells.iter().filter(|c| c.alive) {
        for s in &c.syn {
            if valid(c, s) {
                deg[s.pre.idx as usize + 1] += 1;
            }
        }
    }
    for i in 0..n {
        deg[i + 1] += deg[i];
    }
    let offs = deg.clone();
    let mut fill = deg;
    let mut adj = vec![0u32; offs[n] as usize];
    for (post, c) in w.cells.iter().enumerate() {
        if !c.alive {
            continue;
        }
        for s in &c.syn {
            if valid(c, s) {
                let k = &mut fill[s.pre.idx as usize];
                adj[*k as usize] = post as u32;
                *k += 1;
            }
        }
    }
    (offs, adj)
}

fn bfs(offs: &[u32], adj: &[u32], seen: &mut [bool], mut queue: Vec<u32>) {
    while let Some(i) = queue.pop() {
        for &j in &adj[offs[i as usize] as usize..offs[i as usize + 1] as usize] {
            if !seen[j as usize] {
                seen[j as usize] = true;
                queue.push(j);
            }
        }
    }
}

pub fn arcs(w: &World, min_w: f32) -> Arcs {
    let n = w.cells.len();
    let (offs, adj) = forward_graph(w, min_w);
    let mut from_sensor = vec![false; n];
    let seeds: Vec<u32> =
        (0..n).filter(|&i| w.cells[i].alive && w.cells[i].kind == CellType::Sensor).map(|i| i as u32).collect();
    for &s in &seeds {
        from_sensor[s as usize] = true;
    }
    bfs(&offs, &adj, &mut from_sensor, seeds);

    let mut via_neuron = vec![false; n];
    let seeds: Vec<u32> =
        (0..n).filter(|&i| from_sensor[i] && w.cells[i].kind == CellType::Neuron).map(|i| i as u32).collect();
    for &s in &seeds {
        via_neuron[s as usize] = true;
    }
    bfs(&offs, &adj, &mut via_neuron, seeds);
    Arcs { from_sensor, via_neuron }
}
