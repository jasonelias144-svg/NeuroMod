use neuromod_contract_study::v3::{
    creation::{ground, revise_acrostic, Actuator, Frontier, Stage},
    planner::{next, Action, Decision},
    senses::{fuse, NumericalSense},
};

#[test]
fn reliability_can_outvote_a_noisy_majority_and_ties_abstain() {
    assert_eq!(fuse([Some(('A',1)), Some(('A',1)), Some(('A',1)), Some(('B',6)), None]), Some('B'));
    assert_eq!(fuse([Some(('A',2)), Some(('B',2)), None,None,None]), None);
    assert_eq!(fuse([Some(('A',0)), None,None,None,None]), None);
}

#[test]
fn numerical_sense_learns_from_data_and_rejects_invalid_readings() {
    let mut sense = NumericalSense::<2>::default();
    assert_eq!(sense.recognize([1.;3]), None);
    assert!(sense.observe(1,[0.;3]));
    assert!(sense.observe(0,[4.;3]));
    assert!(sense.observe(0,[8.;3]));
    assert_eq!(sense.recognize([3.;3]), None);
    assert!(!sense.observe(1,[f64::NAN;3]));
    assert!(!sense.observe(2,[1.;3]));
    assert_eq!(sense.recognize([5.;3]), Some(0));
}

#[test]
fn detuned_output_needs_a_second_real_measurement() {
    let mut motor = Actuator::default();
    let mut emissions = Vec::new();
    assert!(motor.create(30, 2, |cmd| { emissions.push(cmd); Some(cmd + 7) }));
    assert_eq!(emissions, [30,23]);
    assert!(motor.create(60, 1, |cmd| Some(cmd+7)));
    assert!(!motor.create(60, 1, |cmd| Some(cmd+3)));
    assert!(!motor.create(60, 2, |_| None));
}

#[test]
fn a_recognized_skill_needs_creation_and_noise_can_stall() {
    let mut skill = Frontier::new(90, 2.try_into().unwrap());
    assert_eq!(skill.update(92,false), Stage::Practice);
    assert_eq!(skill.update(92,true), Stage::Complete);
    let mut noise = Frontier::new(90, 2.try_into().unwrap());
    for _ in 0..2 { assert_eq!(noise.update(10,false), Stage::Study); }
    assert_eq!(noise.update(10,false), Stage::Stalled);
}

#[test]
fn critique_preserves_good_lines_and_abstains_without_partial_revisions() {
    let mut draft = ["Soft rain".into(), "Deep blue".into()];
    let alternatives = ["Green field".into(), "Tall reeds".into()];
    assert_eq!(revise_acrostic(&mut draft, &['S','T'], 2, &alternatives), Some(1));
    assert_eq!(draft, ["Soft rain","Tall reeds"]);
    assert_eq!(revise_acrostic(&mut draft, &['G','Z'], 2, &alternatives), None);
    assert_eq!(draft, ["Soft rain","Tall reeds"]);
}

#[test]
fn an_imagined_route_gets_no_credit_without_an_external_observation() {
    let graph = [(0,1),(1,2)];
    let routes = [[0,4,2],[0,1,2]];
    let grounded = |path: &[u8;3]| path.windows(2).all(|edge| graph.contains(&(edge[0],edge[1])));
    assert_eq!(ground(routes, 1, grounded), None);
    assert_eq!(ground(routes, 2, grounded), Some([0,1,2]));
}

#[test]
fn replan_only_with_available_actions_and_honour_the_horizon() {
    let route = [Action { id: 9, requires: 1, provides: 2 }, Action { id: 5, requires: 2, provides: 4 }];
    assert_eq!(next(1,4,&route,2,false), Decision::Act(9));
    assert_eq!(next(1,4,&route,1,false), Decision::Abstain);
    assert_eq!(next(1,4,&route[1..],2,true), Decision::ReviewMemory);
    assert_eq!(next(5,4,&[],0,false), Decision::Done);
}
