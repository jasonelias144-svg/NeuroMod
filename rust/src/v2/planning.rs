//! Choice of work as needs change, and bounded rehearsal of candidate plans.
use std::collections::{BTreeSet, VecDeque};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role { Forage, Explore, Verify, Sleep }

pub struct Homeostasis {
    energy: u8,
    fatigue: u8,
}

impl Homeostasis {
    pub fn new(energy: u8, fatigue: u8) -> Self {
        Self { energy: energy.min(12), fatigue: fatigue.min(12) }
    }

    pub fn step(&mut self, open_claims: usize) -> Role {
        if self.energy <= 3 {
            self.energy += 6;
            return Role::Forage;
        }
        if self.fatigue >= 6 {
            self.fatigue = 0;
            self.energy -= 1;
            return Role::Sleep;
        }
        self.fatigue += 2;
        self.energy -= 1;
        if open_claims == 0 { Role::Explore } else { Role::Verify }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Transition {
    pub action: u16,
    pub destination: u16,
    pub safe: bool,
}

/// Rehearse on a supplied world model. Returns actions; never executes a transition.
/// Shortest safe plan wins, with supplied transition order breaking ties.
pub fn rehearse(start: u16, goal: u16, horizon: usize,
                model: impl Fn(u16) -> Vec<Transition>) -> Option<Vec<u16>> {
    let mut queue = VecDeque::from([(start, Vec::new())]);
    let mut visited = BTreeSet::from([start]);
    while let Some((state, path)) = queue.pop_front() {
        if state == goal { return Some(path); }
        if path.len() >= horizon { continue; }
        for transition in model(state) {
            if transition.safe && visited.insert(transition.destination) {
                let mut next = path.clone();
                next.push(transition.action);
                queue.push_back((transition.destination, next));
            }
        }
    }
    None
}
