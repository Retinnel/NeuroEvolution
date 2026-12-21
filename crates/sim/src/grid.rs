//! Пространственная хеш-сетка (counting sort), пересобирается каждый тик.

use glam::Vec2;

use crate::cell::Cell;

#[derive(Default, Clone)]
pub struct Grid {
    pub cell: f32,
    pub n: usize,
    pub start: Vec<u32>,
    pub items: Vec<u32>,
}

impl Grid {
    pub fn build(&mut self, cells: &[Cell], world: f32, bucket: f32) {
        let n = (world / bucket).floor().max(1.0) as usize;
        self.n = n;
        self.cell = world / n as f32;
        let nb = n * n;
        self.start.clear();
        self.start.resize(nb + 1, 0);
        let mut bucket_of = Vec::with_capacity(cells.len());
        for c in cells {
            if c.alive {
                let b = self.bucket(c.pos);
                self.start[b + 1] += 1;
                bucket_of.push(b as u32);
            } else {
                bucket_of.push(u32::MAX);
            }
        }
        for i in 0..nb {
            self.start[i + 1] += self.start[i];
        }
        let mut fill = self.start.clone();
        self.items.clear();
        self.items.resize(self.start[nb] as usize, 0);
        for (i, &b) in bucket_of.iter().enumerate() {
            if b != u32::MAX {
                let slot = &mut fill[b as usize];
                self.items[*slot as usize] = i as u32;
                *slot += 1;
            }
        }
    }

    #[inline]
    pub fn bucket(&self, p: Vec2) -> usize {
        let n = self.n as i32;
        let x = ((p.x / self.cell) as i32).rem_euclid(n);
        let y = ((p.y / self.cell) as i32).rem_euclid(n);
        (y * n + x) as usize
    }

    /// Вызывает `f` для всех клеток в квадрате радиуса `r` вокруг `p` (без проверки расстояния).
    #[inline]
    pub fn for_each_near(&self, p: Vec2, r: f32, mut f: impl FnMut(u32)) {
        let n = self.n as i32;
        let br = ((r / self.cell).ceil() as i32).min((n - 1) / 2).max(0);
        let cx = (p.x / self.cell).floor() as i32;
        let cy = (p.y / self.cell).floor() as i32;
        for dy in -br..=br {
            let y = (cy + dy).rem_euclid(n);
            for dx in -br..=br {
                let x = (cx + dx).rem_euclid(n);
                let b = (y * n + x) as usize;
                for &i in &self.items[self.start[b] as usize..self.start[b + 1] as usize] {
                    f(i);
                }
            }
        }
    }
}
