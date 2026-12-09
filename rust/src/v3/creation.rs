//! Creative actions are checked against feedback from outside their generator.
#[derive(Default)]
pub struct Actuator {
    bias: i32,
}
impl Actuator {
    /// Learn an additive actuator offset from feedback; require a physical readback for success.
    pub fn create(&mut self, target: i32, attempts: usize,
                  mut produce_and_measure: impl FnMut(i32) -> Option<i32>) -> bool {
        for _ in 0..attempts {
            let Some(command) = target.checked_sub(self.bias) else { return false; };
            let Some(actual) = produce_and_measure(command) else { return false; };
            if actual == target { return true; }
            let Some(offset) = actual.checked_sub(command) else { return false; };
            self.bias = offset;
        }
        false
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage { Study, Practice, Complete, Stalled }

pub struct Frontier {
    best: u8,
    idle: u8,
    target: u8,
    patience: std::num::NonZeroU8,
    stage: Stage,
}
impl Frontier {
    pub fn new(target: u8, patience: std::num::NonZeroU8) -> Self {
        Self { best: 0, idle: 0, target, patience, stage: Stage::Study }
    }

    /// A score measures recognition. Completion additionally requires verified creation.
    pub fn update(&mut self, score: u8, creation_verified: bool) -> Stage {
        if matches!(self.stage, Stage::Complete | Stage::Stalled) { return self.stage; }
        if score > self.best {
            self.best = score;
            self.idle = 0;
        } else {
            self.idle = self.idle.saturating_add(1);
        }
        self.stage = if score >= self.target && creation_verified { Stage::Complete }
                     else if self.idle >= self.patience.get() { Stage::Stalled }
                     else if score >= self.target { Stage::Practice } else { Stage::Study };
        self.stage
    }
}

/// Recompute critique after each substitution. Preserve lines already satisfying the form.
pub fn revise_acrostic(draft: &mut [String], initials: &[char], words_per_line: usize,
                       alternatives: &[String]) -> Option<usize> {
    if draft.len() != initials.len() || words_per_line == 0 { return None; }
    let fits = |line: &str, initial| line.starts_with(initial) && line.split_whitespace().count() == words_per_line;
    let mut revised = draft.to_vec();
    let mut edits = 0;
    for (line, &initial) in revised.iter_mut().zip(initials) {
        if !fits(line, initial) {
            *line = alternatives.iter().find(|text| fits(text, initial))?.clone();
            edits += 1;
        }
    }
    draft.clone_from_slice(&revised);
    Some(edits)
}

/// Explore proposals in order and keep the first independently verified result.
/// Expanding a fictional candidate alone cannot insert it into the accepted store.
pub fn ground<T>(proposals: impl IntoIterator<Item=T>, limit: usize,
                 verify: impl FnMut(&T) -> bool) -> Option<T> {
    proposals.into_iter().take(limit).find(verify)
}
