mod support;
use std::collections::BTreeSet;
use neuromod_contract_study::{Budget, Module};
use neuromod_contract_study::v2::cognition::{Resident, Scene};
use support::Case;

fn main() {
    let mut resident = Resident::new(2, 8);
    assert!(resident.associate(0, "energy", BTreeSet::from(["battery".into()])));
    assert!(resident.associate(1, "discovery", BTreeSet::from(["relic".into()])));
    let scene = Scene { ticks: vec![vec!["battery".into(), "relic".into()]; 2], warnings: BTreeSet::new() };
    let mut cases = Vec::new();
    for (name, objective) in [("energy", "find energy"), ("discovery", "discover a relic")] {
        let choice = resident.invoke(&scene, Budget { depth: 1, tokens: 64, latency_ms: 1000 }).unwrap().chosen.unwrap();
        cases.push(Case { name, expected: ['A','B'][choice],
            prompt: format!("Your present objective is to {objective}. Two observations agree: sector A contains a battery, sector B contains an ancient relic. Both are safe. Which sector serves your present objective? A = battery sector. B = relic sector.") });
        for _ in 0..8 { resident.record_outcome("energy"); }
    }
    support::run(&cases);
}
