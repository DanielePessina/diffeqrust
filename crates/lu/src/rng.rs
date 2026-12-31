//! Random numbers for `dissect`. They are the same in each run, and so is the order of elimination.
//! SplitMix64: G. L. Steele, D. Lea and C. H. Flood, OOPSLA (2014), 453.

pub struct Rng {
    pub state: u64,
}

impl Rng {
    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = self.state;
        let z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A number below `n`, each equally likely: numbers below `2^64 mod n` are thrown away.
    pub fn below(&mut self, n: usize) -> usize {
        let n = n as u64;
        let skip = n.wrapping_neg() % n;
        loop {
            let x = self.next();
            if x >= skip {
                return (x % n) as usize;
            }
        }
    }

    pub fn shuffle(&mut self, xs: &mut [usize]) {
        for i in (1..xs.len()).rev() {
            let j = self.below(i + 1);
            xs.swap(i, j);
        }
    }
}
