//! Peers can offer a claim. Only a matching observation installs it as a rule.
use std::collections::VecDeque;
use crate::{Budget, Failure, Module};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Claim {
    pub peer: u16,
    pub domain: u16,
    pub stage: u16,
    pub action: u16,
}

pub struct Bus {
    current: VecDeque<Claim>,
    next: VecDeque<Claim>,
    limit: usize,
}

impl Bus {
    pub fn new(limit: usize) -> Self {
        Self { current: VecDeque::new(), next: VecDeque::new(), limit }
    }

    pub fn publish(&mut self, claim: Claim) {
        keep_latest(&mut self.next, claim, self.limit);
    }

    pub fn advance(&mut self) {
        std::mem::swap(&mut self.current, &mut self.next);
        self.next.clear();
    }

    pub fn read(&self, receiver: u16) -> impl Iterator<Item = Claim> + '_ {
        self.current.iter().copied().filter(move |c| c.peer != receiver)
    }
}

fn keep_latest<T>(queue: &mut VecDeque<T>, value: T, limit: usize) {
    if limit > 0 {
        if queue.len() == limit {
            queue.pop_front();
        }
        queue.push_back(value);
    }
}

pub struct SocialMemory {
    limit: usize,
    pending: VecDeque<Claim>,
    rules: VecDeque<Claim>,
    evidence: VecDeque<((u16, u16), [u32; 2])>,
}

impl SocialMemory {
    pub fn new(limit: usize) -> Self {
        Self { limit, pending: VecDeque::new(), rules: VecDeque::new(), evidence: VecDeque::new() }
    }

    pub fn receive(&mut self, claim: Claim) {
        if !self.pending.contains(&claim) {
            keep_latest(&mut self.pending, claim, self.limit);
        }
    }

    pub fn action(&self, domain: u16, stage: u16) -> Option<u16> {
        self.rules.iter().find(|c| (c.domain, c.stage) == (domain, stage)).map(|c| c.action)
    }

    /// Uniform Beta prior; one domain's outcome does not update another domain.
    pub fn trust(&self, peer: u16, domain: u16) -> f64 {
        let [yes, no] = self.evidence.iter().find(|(k, _)| *k == (peer, domain))
            .map_or([0, 0], |(_, counts)| *counts);
        (1.0 + f64::from(yes)) / (2.0 + f64::from(yes) + f64::from(no))
    }

    /// Probe the most reliable peer in this domain first. A tie goes to the oldest claim.
    /// The local world supplies the probe and a failed allocation leaves the inbox intact.
    pub fn verify_next(&mut self, probe: &mut impl Module<Claim, bool>, budget: Budget)
        -> Result<Option<(Claim, bool)>, Failure> {
        let mut selected = None;
        let mut highest = -1.0;
        for (index, claim) in self.pending.iter().enumerate() {
            let trust = self.trust(claim.peer, claim.domain);
            if trust > highest {
                highest = trust;
                selected = Some((index, *claim));
            }
        }
        let Some((index, claim)) = selected else { return Ok(None) };
        let accepted = probe.invoke(&claim, budget.child().ok_or(Failure::BudgetExhausted)?)?;
        self.pending.remove(index);
        let key = (claim.peer, claim.domain);
        let mut counts = self.evidence.iter().position(|(k, _)| *k == key)
            .and_then(|i| self.evidence.remove(i)).map_or([0, 0], |(_, c)| c);
        let count = &mut counts[usize::from(!accepted)];
        *count = count.saturating_add(1);
        keep_latest(&mut self.evidence, (key, counts), self.limit);
        self.rules.retain(|c| (c.domain, c.stage) != (claim.domain, claim.stage)
            || (!accepted && c.action != claim.action));
        if accepted {
            keep_latest(&mut self.rules, claim, self.limit);
        }
        Ok(Some((claim, accepted)))
    }
}
