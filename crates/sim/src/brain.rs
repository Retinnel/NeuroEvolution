//! Мозг по чертежу: у каждой клетки тела свои настройки, у каждой связи свой врождённый вес. Часть генома.
//!
//! Раньше веса задавались на пару типов клеток («любой сенсор → любой мотор»), все глаза тела чуяли одну и ту
//! же смесь, а сигнал шёл только между соседями. Такой мозг не мог поручить один глаз еде, а другой стенам
//! и свернуть одним мотором, поэтому нейронам нечего было решать.

use serde::{Deserialize, Serialize};

use crate::genome::{CellType, Genome, SENSE_CH};
use crate::plan::{Plan, Slot};
use crate::rng::Rng;

/// Каналы глаза: свет, еда, чужие впереди, касание чужих, стена впереди.
pub const EYE_CH: usize = SENSE_CH + 1;
/// Больше входов у одной клетки не бывает.
pub const MAX_INPUTS: usize = 12;

/// Настройки одного места чертежа.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Node {
    pub bias: f32,
    /// Скорость отклика за тик: 0.5 — рефлекс, 0.01 — память примерно на сотню тиков.
    pub rate: f32,
    /// Чувствительность глаза к каждому каналу.
    pub sense: [f32; EYE_CH],
}

/// Связь между местами чертежа. Длина не ограничена: клетка дотягивается аксоном через всё тело.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Wire {
    pub from: u16,
    pub to: u16,
    pub w: f32,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Brain {
    /// По одному на место чертежа, в том же порядке.
    pub nodes: Vec<Node>,
    pub wires: Vec<Wire>,
}

fn random_node(kind: CellType, rng: &mut Rng) -> Node {
    let mut sense = [0.0; EYE_CH];
    // Новый глаз — специалист: чует что-то одно.
    sense[rng.below(EYE_CH)] = rng.normal() * 1.5;
    let idle = if kind == CellType::Motor { 0.3 } else { 0.0 };
    Node { bias: idle + rng.normal() * 0.3, rate: kind.neural_tau(), sense }
}

/// Место, симметричное `k` относительно оси тела.
fn mirror(plan: &Plan, k: usize) -> Option<usize> {
    let s = plan.0[k];
    plan.at(s.q + s.r, -s.r).filter(|&m| m != k && plan.0[m].kind == s.kind)
}

impl Brain {
    /// Подходит ли мозг к телу. Пустой мозг — геном прежних законов.
    pub fn fits(&self, plan: &Plan) -> bool {
        self.nodes.len() == plan.0.len()
    }

    /// Мозг, который повторяет прежние правила: соседи связаны весами своих типов, все глаза одинаковы.
    pub fn from_genome(g: &Genome) -> Self {
        let slots = &g.plan.0;
        let mut sense = [0.0; EYE_CH];
        sense[..SENSE_CH].copy_from_slice(&g.sensor_tuning);
        let nodes =
            slots.iter().map(|s| Node { bias: g.bias[s.kind as usize], rate: s.kind.neural_tau(), sense }).collect();
        let mut brain = Self { nodes, wires: Vec::new() };
        for (b, to) in slots.iter().enumerate() {
            for (a, from) in slots.iter().enumerate() {
                let w = g.syn_init[from.kind as usize][to.kind as usize];
                if from.touches(*to) && w.abs() > 0.15 {
                    brain.connect(&g.plan, a, b, w);
                }
            }
        }
        brain
    }

    /// Предок-штурман: пять клеток, один глаз и два мотора друг за другом. Передним управляет глаз, задний слегка
    /// тянет всегда. Такое тело в двух запусках из трёх нашёл отбор мутациями на задаче «доплыть до еды среди стен»:
    /// почти вдвое быстрее, чем глаз с одним мотором. В мире он соревнуется со всеми на равных.
    pub fn helmsman() -> (Plan, Self) {
        use CellType::{Motor, Mouth, Sensor};
        let body = [(0, 1, Mouth), (0, 0, Motor), (1, 0, Sensor), (1, -1, Mouth), (-1, 0, Motor)];
        let plan = Plan(body.map(|(q, r, kind)| Slot { q, r, kind }).to_vec());
        let node = |s: &Slot| Node { bias: 0.0, rate: s.kind.neural_tau(), sense: [0.0; EYE_CH] };
        let mut nodes: Vec<Node> = plan.0.iter().map(node).collect();
        nodes[2].sense[1] = 2.4;
        nodes[4].bias = 0.3;
        (plan, Self { nodes, wires: vec![Wire { from: 2, to: 1, w: 2.3 }] })
    }

    /// Добавить связь, если обе клетки нервные, такой ещё нет и у `to` есть место.
    fn connect(&mut self, plan: &Plan, from: usize, to: usize, w: f32) {
        let (from16, to16) = (from as u16, to as u16);
        let inputs = self.wires.iter().filter(|x| x.to == to16).count();
        let known = self.wires.iter().any(|x| (x.from, x.to) == (from16, to16));
        let neural = plan.0[from].kind.is_neural() && plan.0[to].kind.is_neural();
        if from != to && neural && !known && inputs < MAX_INPUTS {
            self.wires.push(Wire { from: from16, to: to16, w });
        }
    }

    fn pick(plan: &Plan, rng: &mut Rng, kinds: &[CellType]) -> Option<usize> {
        let fit: Vec<usize> = (0..plan.0.len()).filter(|&k| kinds.contains(&plan.0[k].kind)).collect();
        if fit.is_empty() { None } else { Some(fit[rng.below(fit.len())]) }
    }

    /// Чертёж изменился с `old` на `new`: мозг переезжает вместе с клетками, а новые нервные клетки сразу
    /// получают связи, иначе они были бы мёртвым грузом и мутация никогда не закреплялась.
    pub fn follow(&mut self, old: &Plan, new: &Plan, rng: &mut Rng) {
        let source: Vec<Option<usize>> =
            new.0.iter().map(|s| old.at(s.q, s.r).filter(|&k| old.0[k].kind == s.kind)).collect();
        let before = std::mem::take(self);
        let mut place = vec![None; old.0.len()];
        for (k, s) in source.iter().enumerate() {
            match s {
                Some(o) => {
                    place[*o] = Some(k as u16);
                    self.nodes.push(before.nodes[*o].clone());
                }
                None => self.nodes.push(random_node(new.0[k].kind, rng)),
            }
        }
        for x in before.wires {
            if let (Some(from), Some(to)) = (place[x.from as usize], place[x.to as usize]) {
                self.wires.push(Wire { from, to, w: x.w });
            }
        }
        use CellType::{Motor, Neuron, Sensor};
        for k in (0..new.0.len()).filter(|&k| source[k].is_none()) {
            let w = rng.normal() * 1.5;
            match new.0[k].kind {
                Sensor => {
                    if let Some(to) = Self::pick(new, rng, &[Motor, Neuron]) {
                        self.connect(new, k, to, w);
                    }
                }
                Motor => {
                    if let Some(from) = Self::pick(new, rng, &[Sensor, Neuron]) {
                        self.connect(new, from, k, w);
                    }
                }
                Neuron => {
                    // Нейрон встаёт в разрыв готовой связи: вход у него осмысленный, выход сперва слабый.
                    if !self.wires.is_empty() {
                        let x = self.wires[rng.below(self.wires.len())].clone();
                        self.connect(new, x.from as usize, k, 1.5);
                        self.connect(new, k, x.to as usize, w * 0.5);
                    }
                }
                _ => {}
            }
        }
    }

    /// Одна мутация мозга. Половина правок повторяется на симметричных клетках: левая и правая сторона
    /// учатся вместе.
    pub fn mutate(&mut self, plan: &Plan, rng: &mut Rng, max_wires: usize) {
        use CellType::{Motor, Mouth, Neuron, Sensor};
        let both = rng.chance(0.5);
        let x = rng.f32();
        if x < 0.45 && !self.wires.is_empty() {
            let k = rng.below(self.wires.len());
            let d = rng.normal() * 0.6;
            let flip = rng.chance(0.08);
            let (a, b) = (self.wires[k].from as usize, self.wires[k].to as usize);
            let twin = (mirror(plan, a).unwrap_or(a) as u16, mirror(plan, b).unwrap_or(b) as u16);
            let main = (a as u16, b as u16);
            for w in &mut self.wires {
                let here = (w.from, w.to);
                if here == main || (both && here == twin) {
                    w.w = if flip { -w.w } else { w.w + d }.clamp(-4.0, 4.0);
                }
            }
        } else if x < 0.6 {
            let from = Self::pick(plan, rng, &[Sensor, Neuron]);
            let to = Self::pick(plan, rng, &[Motor, Neuron, Motor, Mouth]);
            let w = rng.normal() * 1.2;
            if let (Some(from), Some(to)) = (from, to) {
                if self.wires.len() < max_wires {
                    self.connect(plan, from, to, w);
                }
                if both && self.wires.len() < max_wires {
                    let (from, to) = (mirror(plan, from).unwrap_or(from), mirror(plan, to).unwrap_or(to));
                    self.connect(plan, from, to, w);
                }
            }
        } else if x < 0.7 {
            if !self.wires.is_empty() {
                let k = rng.below(self.wires.len());
                self.wires.swap_remove(k);
            }
        } else if let Some(k) = Self::pick(plan, rng, &[Sensor, Neuron, Motor, Mouth]) {
            let twin = mirror(plan, k).filter(|_| both);
            let what = rng.f32();
            let (d, ch) = (rng.normal(), rng.below(EYE_CH));
            for k in [Some(k), twin].into_iter().flatten() {
                let n = &mut self.nodes[k];
                if plan.0[k].kind == Sensor && what < 0.7 {
                    n.sense[ch] = if what < 0.1 { 0.0 } else { (n.sense[ch] + d * 0.7).clamp(-4.0, 4.0) };
                } else if what < 0.85 {
                    n.bias = (n.bias + d * 0.3).clamp(-3.0, 3.0);
                } else {
                    n.rate = (n.rate * (d * 0.7).exp()).clamp(0.005, 1.0);
                }
            }
        }
    }
}
