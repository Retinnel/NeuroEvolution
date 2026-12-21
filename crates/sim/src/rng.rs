//! Детерминированный ГСЧ без внешних зависимостей (сериализуется вместе с миром).

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed ^ 0x9E37_79B9_7F4A_7C15 }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        mix64(self.state)
    }

    /// [0, 1)
    pub fn f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    pub fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.f32()
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n.max(1) as u64) as usize
    }

    pub fn chance(&mut self, p: f32) -> bool {
        self.f32() < p
    }

    /// Стандартное нормальное (Box–Muller).
    pub fn normal(&mut self) -> f32 {
        let u1 = self.f32().max(1e-7);
        let u2 = self.f32();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

#[inline]
pub fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Безсостоятельный шум для параллельных проходов: [0, 1).
#[inline]
pub fn hash01(a: u64, b: u64) -> f32 {
    let h = mix64(a.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ mix64(b.wrapping_add(0x632B_E59B_D9B4_E019)));
    (h >> 40) as f32 / (1u64 << 24) as f32
}

/// [-1, 1)
#[inline]
pub fn hash_signed(a: u64, b: u64) -> f32 {
    hash01(a, b) * 2.0 - 1.0
}

/// Случайный seed до миллиона: его легко записать и повторить.
pub fn random_seed() -> u64 {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64);
    mix64(t.unwrap_or(1)) % 1_000_000
}
