//! Reliability-weighted observations and a compact learned numerical sense.
use std::collections::BTreeMap;

/// Slots in order: visual, audio, text, numerical and general telemetry.
/// The caller supplies one vote per available modality, with measured confidence.
pub fn fuse<L: Copy + Ord>(votes: [Option<(L, u16)>; 5]) -> Option<L> {
    let mut totals = BTreeMap::new();
    for (label, confidence) in votes.into_iter().flatten() {
        *totals.entry(label).or_insert(0u32) += u32::from(confidence);
    }
    let highest = totals.values().copied().max()?;
    let mut winners = totals.into_iter().filter(|(_, weight)| *weight == highest);
    let (label, _) = winners.next()?;
    (highest > 0 && winners.next().is_none()).then_some(label)
}

/// Train one centroid per class from triples; storage is independent of sample count.
pub struct NumericalSense<const N: usize> {
    classes: [(u32, [f64; 3]); N],
}

impl<const N: usize> Default for NumericalSense<N> {
    fn default() -> Self { Self { classes: [(0, [0.0; 3]); N] } }
}

impl<const N: usize> NumericalSense<N> {
    pub fn observe(&mut self, label: usize, reading: [f64; 3]) -> bool {
        let Some((count, mean)) = self.classes.get_mut(label) else { return false; };
        if !reading.iter().all(|v| v.is_finite()) || *count == u32::MAX { return false; }
        let mut next = *mean;
        for (axis, value) in next.iter_mut().zip(reading) {
            *axis += (value - *axis) / f64::from(*count + 1);
        }
        if !next.iter().all(|v| v.is_finite()) { return false; }
        *count += 1;
        *mean = next;
        true
    }

    pub fn recognize(&self, reading: [f64; 3]) -> Option<usize> {
        if !reading.iter().all(|v| v.is_finite()) { return None; }
        let mut best = f64::INFINITY;
        let mut winner = None;
        for (label, (count, mean)) in self.classes.iter().enumerate() {
            if *count == 0 { continue; }
            let distance: f64 = mean.iter().zip(reading).map(|(a,b)| (a-b).powi(2)).sum();
            if distance < best {
                best = distance;
                winner = Some(label);
            } else if distance == best {
                winner = None;
            }
        }
        winner
    }
}
