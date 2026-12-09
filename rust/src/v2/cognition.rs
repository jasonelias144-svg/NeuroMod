//! Bounded associative recall and advisory choices that can be vetoed.
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use crate::{Budget, Failure, Module};

pub struct Engram {
    pub name: String,
    pub cues: BTreeSet<String>,
    pub features: BTreeSet<String>,
}

pub struct Memory {
    capacity: usize,
    entries: VecDeque<Engram>,
}

impl Memory {
    pub fn new(capacity: usize) -> Self {
        Self { capacity, entries: VecDeque::new() }
    }

    pub fn store(&mut self, engram: Engram) {
        if self.capacity == 0 { return; }
        self.entries.retain(|e| e.name != engram.name);
        if self.entries.len() == self.capacity { self.entries.pop_front(); }
        self.entries.push_back(engram);
    }

    /// Each matching memory contributes its features and can activate another memory next hop.
    pub fn recall(&self, cues: &[String], hops: usize) -> BTreeSet<String> {
        let mut frontier: BTreeSet<_> = cues.iter().collect();
        let mut seen = BTreeSet::new();
        let mut output = BTreeSet::new();
        for _ in 0..hops {
            let mut next = BTreeSet::new();
            for (i, engram) in self.entries.iter().enumerate() {
                if !seen.contains(&i) && engram.cues.iter().any(|cue| frontier.contains(cue)) {
                    seen.insert(i);
                    next.extend(&engram.features);
                    output.extend(engram.features.iter().cloned());
                }
            }
            if next.is_empty() { break; }
            frontier = next;
        }
        output
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Purpose { Energy, Discovery, Alliance }

impl Purpose {
    pub fn tag(self) -> &'static str {
        match self { Self::Energy => "energy", Self::Discovery => "discovery", Self::Alliance => "alliance" }
    }
}

pub struct Scene {
    pub ticks: Vec<Vec<String>>,
    pub warnings: BTreeSet<usize>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Advice {
    pub suggested: Option<usize>,
    pub chosen: Option<usize>,
    pub vetoed: bool,
}

pub struct Resident {
    pub memory: Memory,
    pub purpose: Purpose,
    sectors: usize,
    /// Only recognized memory features vote, so background noise never invents a sector.
    signals: BTreeMap<String, (usize, String)>,
    milestones: u8,
}

impl Resident {
    pub fn new(sectors: usize, memory_capacity: usize) -> Self {
        Self { memory: Memory::new(memory_capacity), purpose: Purpose::Energy,
               sectors, signals: BTreeMap::new(), milestones: 0 }
    }

    /// Register one of the four supported associations per sector from supplied examples.
    pub fn associate(&mut self, sector: usize, kind: &str, cues: BTreeSet<String>) -> bool {
        if sector >= self.sectors || !matches!(kind, "energy" | "discovery" | "alliance" | "hazard") {
            return false;
        }
        let signal = format!("sector-{sector}-{kind}");
        self.signals.insert(signal.clone(), (sector, kind.to_owned()));
        self.memory.store(Engram { name: signal.clone(), cues, features: BTreeSet::from([signal]) });
        true
    }

    pub fn record_outcome(&mut self, outcome: &str) {
        if outcome != self.purpose.tag() || self.purpose == Purpose::Alliance { return; }
        self.milestones += 1;
        if self.milestones == 8 {
            self.purpose = match self.purpose {
                Purpose::Energy => Purpose::Discovery,
                _ => Purpose::Alliance,
            };
            self.milestones = 0;
        }
    }
}

impl Module<Scene, Advice> for Resident {
    fn invoke(&mut self, scene: &Scene, budget: Budget) -> Result<Advice, Failure> {
        if budget.latency_ms == 0 || budget.tokens == 0 { return Err(Failure::BudgetExhausted); }
        let mut evidence = vec![0usize; self.sectors];
        let mut hazard = vec![0usize; self.sectors];
        for tick in &scene.ticks {
            for feature in self.memory.recall(tick, 2) {
                if let Some((sector, kind)) = self.signals.get(&feature) {
                    if kind == self.purpose.tag() { evidence[*sector] += 1; }
                    if kind == "hazard" { hazard[*sector] += 1; }
                }
            }
        }
        let blocked = |s: usize| scene.warnings.contains(&s) || hazard[s] >= 2;
        let best = |respect_veto: bool| (0..self.sectors)
            .filter(|&s| evidence[s] >= 2 && !(respect_veto && blocked(s)))
            .max_by_key(|&s| (evidence[s], std::cmp::Reverse(s)));
        let suggested = best(false);
        Ok(Advice { suggested, chosen: best(true), vetoed: suggested.is_some_and(blocked) })
    }
}
