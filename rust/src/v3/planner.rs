//! Replan one decision at a time from observed facts and currently available operators.
use crate::v2::planning::{rehearse, Transition};

#[derive(Clone, Copy)]
pub struct Action {
    pub id: u16,
    pub requires: u16,
    pub provides: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision { Done, Act(u16), ReviewMemory, Abstain }

pub fn next(facts: u16, goal: u16, actions: &[Action], horizon: usize,
            unseen_memory: bool) -> Decision {
    let reached = |state| state & goal == goal;
    if reached(facts) { return Decision::Done; }
    let plan = rehearse(facts, goal, horizon, |state| {
        actions.iter().filter(|op| state & op.requires == op.requires)
            .map(|op| {
                let after = state | op.provides;
                Transition { action: op.id, destination: if reached(after) { goal } else { after }, safe: true }
            }).collect()
    });
    match plan.and_then(|p| p.first().copied()) {
        Some(id) => Decision::Act(id),
        None if unseen_memory => Decision::ReviewMemory,
        None => Decision::Abstain,
    }
}
