use std::collections::BTreeSet;
use neuromod_contract_study::{Budget, Failure, Module, Specialist};
use neuromod_contract_study::v2::{
    cognition::{Engram, Memory, Purpose, Resident, Scene},
    dialect::{Listener, Pair}, planning::{Homeostasis, Role, Transition, rehearse},
    society::{Bus, Claim, SocialMemory},
};

fn budget() -> Budget { Budget { depth: 2, latency_ms: 1000, tokens: 50 } }

#[test]
fn claims_wait_for_a_local_probe_and_can_be_revoked_after_a_world_shift() {
    let mut bus = Bus::new(4);
    let report = Claim { peer: 1, domain: 2, stage: 0, action: 3 };
    bus.publish(report);
    assert_eq!(bus.read(2).count(), 0);
    bus.advance();
    assert_eq!(bus.read(1).count(), 0);
    assert_eq!(bus.read(2).count(), bus.read(3).count());
    let mut memory = SocialMemory::new(4);
    memory.receive(bus.read(2).next().unwrap());
    let mut probe = Specialist(|c: &Claim| c.action == 3);
    assert_eq!(memory.action(2, 0), None);
    assert_eq!(memory.verify_next(&mut probe, Budget { depth: 0, ..budget() }), Err(Failure::BudgetExhausted));
    memory.verify_next(&mut probe, budget()).unwrap();
    assert_eq!(memory.action(2, 0), Some(3));
    assert!(memory.trust(1, 2) > 0.5);
    assert_eq!(memory.trust(1, 0), 0.5);
    memory.receive(report);
    memory.verify_next(&mut Specialist(|_: &Claim| false), budget()).unwrap();
    assert_eq!(memory.action(2, 0), None);
    assert_eq!(memory.trust(1, 2), 0.5);
}

#[test]
fn bus_and_quarantine_have_caps_and_evict_the_oldest() {
    let mut bus = Bus::new(2);
    for peer in 0..5 { bus.publish(Claim { peer, domain: 0, stage: peer, action: 0 }); }
    bus.advance();
    assert_eq!(bus.read(9).map(|x| x.peer).collect::<Vec<_>>(), vec![3, 4]);
    let mut memory = SocialMemory::new(1);
    for claim in bus.read(9) { memory.receive(claim); }
    assert_eq!(memory.verify_next(&mut Specialist(|_: &Claim| true), budget()).unwrap().unwrap().0.peer, 4);
    assert_eq!(memory.verify_next(&mut Specialist(|_: &Claim| true), budget()).unwrap(), None);
}

#[test]
fn learn_two_dialects_from_joint_reward_and_decode_unseen_combinations() {
    let mut listener = Listener::default();
    let held_out = [Pair(2, 1), Pair(3, 0)];
    for (category, mode) in [([2, 1, 3, 0], [1, 0]), ([1, 0, 2, 3], [0, 1])] {
        let transmit = |p: Pair| Pair(category[p.0 as usize], mode[p.1 as usize]);
        for _ in 0..48 {
            for c in 0..4 {
                for m in 0..2 {
                    let meaning = Pair(c, m);
                    if held_out.contains(&meaning) { continue; }
                    let signal = transmit(meaning);
                    let guess = listener.guess(signal).unwrap();
                    listener.feedback(signal, guess, guess == meaning);
                }
            }
        }
        for meaning in held_out { assert_eq!(listener.guess(transmit(meaning)), Some(meaning)); }
    }
    assert_eq!(listener.guess(Pair(4, 0)), None);
}

#[test]
fn residents_with_different_needs_share_work_and_resume_after_rest() {
    let mut tired = Homeostasis::new(7, 6);
    let mut alert = Homeostasis::new(7, 1);
    let mut hungry = Homeostasis::new(2, 2);
    assert_eq!(tired.step(1), Role::Sleep);
    assert_eq!(alert.step(1), Role::Verify);
    assert_eq!(hungry.step(1), Role::Forage);
    assert_eq!(tired.step(0), Role::Explore);
    assert_eq!(hungry.step(0), Role::Explore);
}

#[test]
fn project_branches_without_committing_to_the_first_apparent_shortcut() {
    let edge = |a, d, s| Transition { action: a, destination: d, safe: s };
    let model = |state| match state {
        0 => vec![edge(8, 2, false), edge(3, 1, true)],
        1 => vec![edge(1, 0, true), edge(5, 2, true)],
        _ => vec![],
    };
    assert_eq!(rehearse(0, 2, 1, model), None);
    assert_eq!(rehearse(0, 2, 2, model), Some(vec![3, 5]));
    assert_eq!(rehearse(2, 2, 0, model), Some(vec![]));
}

fn strings(words: &[&str]) -> BTreeSet<String> { words.iter().map(|s| s.to_string()).collect() }
fn engram(name: &str, cue: &str, features: &[&str]) -> Engram {
    Engram { name: name.into(), cues: strings(&[cue]), features: strings(features) }
}

#[test]
fn memory_blends_features_across_hops_and_evicts_within_capacity() {
    let mut lake = Memory::new(3);
    lake.store(engram("a", "ripple", &["fish", "blue"]));
    lake.store(engram("b", "fish", &["scales"]));
    lake.store(engram("c", "feather", &["wings"]));
    let cues = vec!["ripple".into(), "feather".into()];
    assert_eq!(lake.recall(&cues, 2), strings(&["fish", "blue", "scales", "wings"]));
    assert!(!lake.recall(&cues, 1).contains("scales"));
    lake.store(engram("d", "chime", &["bell"]));
    assert_eq!(lake.recall(&cues, 4), strings(&["wings"]));
}

#[test]
fn change_the_goal_keep_the_cues_and_allow_abstention() {
    let mut agent = Resident::new(2, 4);
    agent.associate(0, "energy", strings(&["x"]));
    agent.associate(1, "discovery", strings(&["y"]));
    let mut scene = Scene { ticks: vec![vec!["x".into(), "y".into()]; 2], warnings: BTreeSet::new() };
    assert_eq!(agent.invoke(&scene, budget()).unwrap().chosen, Some(0));
    for _ in 0..8 { agent.record_outcome("energy"); }
    assert_eq!(agent.purpose, Purpose::Discovery);
    assert_eq!(agent.invoke(&scene, budget()).unwrap().chosen, Some(1));
    scene.warnings.insert(1);
    let advice = agent.invoke(&scene, budget()).unwrap();
    assert_eq!((advice.suggested, advice.chosen, advice.vetoed), (Some(1), None, true));
    assert_eq!(agent.invoke(&scene, Budget { tokens: 0, ..budget() }), Err(Failure::BudgetExhausted));
}

#[test]
fn a_verifier_uses_prior_local_results_only_in_the_relevant_domain() {
    let mut memory = SocialMemory::new(8);
    let reliable = Claim { peer: 4, domain: 2, stage: 0, action: 3 };
    let mut probe = Specialist(|_: &Claim| true);
    memory.receive(reliable);
    memory.verify_next(&mut probe, budget()).unwrap();
    let other_domain = Claim { domain: 3, ..reliable };
    let same_domain = Claim { stage: 1, ..reliable };
    memory.receive(other_domain);
    memory.receive(same_domain);
    assert_eq!(memory.verify_next(&mut probe, budget()).unwrap(), Some((same_domain, true)));
    assert_eq!(memory.verify_next(&mut probe, budget()).unwrap(), Some((other_domain, true)));
}

#[test]
fn weak_single_tick_and_repeated_noise_produce_no_advice() {
    let mut agent = Resident::new(2, 8);
    agent.associate(0, "energy", strings(&["x"]));
    let scene = Scene { ticks: vec![vec!["x".into(); 5], vec!["unknown".into()]], warnings: BTreeSet::new() };
    let advice = agent.invoke(&scene, budget()).unwrap();
    assert_eq!((advice.suggested, advice.chosen, advice.vetoed), (None, None, false));
}
