//! Small statistics tools that give the same result on every machine.

/// splitmix64: a small random generator with a fixed, documented algorithm.
#[derive(Debug, Clone)]
pub struct SplitMix(u64);

impl SplitMix {
    pub fn new(seed: u64) -> SplitMix {
        SplitMix(seed)
    }

    /// A random number from 0 up to, but not including, `n`.
    pub fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        ((z as u128 * n as u128) >> 64) as u64
    }
}

/// How sure a number is, given that other problems could have been picked: draws
/// `n` problems out of the same `n` with replacement, 10,000 times, computes `f`
/// for each draw, and returns the range that holds the middle 95 % of the results.
pub fn bootstrap(n: usize, seed: u64, f: &mut dyn FnMut(&[usize]) -> f64) -> (f64, f64) {
    const DRAWS: usize = 10_000;
    let mut random = SplitMix::new(seed);
    let mut pick = vec![0; n];
    let mut results: Vec<f64> = (0..DRAWS)
        .map(|_| {
            pick.iter_mut().for_each(|p| *p = random.below(n as u64) as usize);
            f(&pick)
        })
        .collect();
    results.sort_by(f64::total_cmp);
    (results[DRAWS / 40], results[DRAWS - 1 - DRAWS / 40])
}
