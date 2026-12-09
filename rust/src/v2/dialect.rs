//! Infer a two-slot dialect from scalar joint reward. A received symbol has no intrinsic meaning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pair(pub u8, pub u8);

#[derive(Clone, Copy)]
struct Reading {
    categories: [u8; 4],
    modes: [u8; 2],
}

impl Reading {
    fn decode(self, signal: Pair) -> Option<Pair> {
        Some(Pair(*self.categories.get(usize::from(signal.0))?, *self.modes.get(usize::from(signal.1))?))
    }
}

pub struct Listener {
    possible: Vec<Reading>,
}

impl Default for Listener {
    fn default() -> Self {
        let mut possible = Vec::with_capacity(48);
        for a in 0..4u8 {
            for b in (0..4).filter(|&v| v != a) {
                for c in (0..4).filter(|&v| v != a && v != b) {
                    let d = 6 - a - b - c;
                    for modes in [[0, 1], [1, 0]] {
                        possible.push(Reading { categories: [a, b, c, d], modes });
                    }
                }
            }
        }
        Self { possible }
    }
}

impl Listener {
    pub fn guess(&self, signal: Pair) -> Option<Pair> {
        self.possible.first()?.decode(signal)
    }

    /// A negative reward eliminates readings that would repeat the failed guess.
    /// An inconsistent lesson reopens the full set, allowing a changed dialect.
    pub fn feedback(&mut self, signal: Pair, attempted: Pair, success: bool) -> bool {
        if [signal, attempted].iter().any(|p| p.0 >= 4 || p.1 >= 2) {
            return false;
        }
        let compatible = |r: &Reading| (r.decode(signal) == Some(attempted)) == success;
        self.possible.retain(compatible);
        if self.possible.is_empty() {
            *self = Self::default();
            self.possible.retain(compatible);
        }
        true
    }
}
