use neuromod_contract_study::{Budget, Failure, Module};
use neuromod_contract_study::v4::*;

const BUDGET: Budget = Budget { depth: 0, tokens: 1, latency_ms: 1000 };

#[test]
fn revisits_reduce_the_value_of_an_attractive_graph_edge() {
    let mut agent = exploration_role(Gait::default());
    let view = View::Graph { here: 4, distress: false, exits: vec![
        Exit { action: 10, destination: 4, cue: 0.9 }, Exit { action: 11, destination: 7, cue: 0.5 },
    ] };
    assert_eq!(agent.invoke(&view, BUDGET), Ok(Command::Take(11)));
    assert_eq!(agent.invoke(&view, Budget { tokens: 0, ..BUDGET }), Err(Failure::BudgetExhausted));
}

#[test]
fn sphere_carries_a_library_insight_into_its_reply() {
    let mut agent = exploration_role(Gait::default());
    let mut signal = RoomSignal { rgb: [0.2,0.5,0.8], spin: 0.3, tempo: 120.0, has_insight: false };
    let room = |signal| View::Room { here: 2, place: Place::Philosophy,
        pending: vec![Place::Philosophy, Place::Library], lanes: vec![(1,Place::Library)], signal };
    assert_eq!(agent.invoke(&room(signal), BUDGET), Ok(Command::Take(1)));
    signal.has_insight = true;
    assert_eq!(agent.invoke(&room(signal), BUDGET), Ok(Command::Express {
        rgb: signal.rgb, spin: signal.spin, tempo: 0.0, intent: "share_insight" }));
}

#[test]
fn a_new_sonar_reading_can_reopen_a_previously_probed_cell() {
    let mut agent = exploration_role(Gait::default());
    let frame = |anomaly| View::Ocean { here: (1,1), echoes: vec![Echo { point: (2,1), anomaly, reef: false }] };
    assert_eq!(agent.invoke(&frame(0.9), BUDGET), Ok(Command::Probe));
    assert_eq!(agent.invoke(&frame(0.9), BUDGET), Ok(Command::Glide((1,0))));
    agent.invoke(&frame(0.1), BUDGET).unwrap();
    assert_eq!(agent.invoke(&frame(0.8), BUDGET), Ok(Command::Probe));
}

#[test]
fn a_portal_preserves_a_lesson_but_expires_the_old_local_coordinates() {
    let mut agent = exploration_role(Gait::default());
    let graph = View::Graph { here: 1, distress: false, exits: vec![] };
    agent.invoke(&graph, BUDGET).unwrap();
    assert_eq!(agent.invoke(&View::Leave { adversity: 1.0 }, BUDGET), Ok(Command::Logged(Body::Navigator)));
    assert!(agent.invoke(&View::Leave { adversity: 1.0 }, BUDGET).is_err());
    let legs = View::Legs { time: 0.1, pitch: 0.0, pitch_rate: 0.0, slip: 0.0 };
    let Command::Joints { hips, .. } = agent.invoke(&legs, BUDGET).unwrap() else { panic!() };
    let mut fresh = exploration_role(Gait::default());
    let Command::Joints { hips: cold, .. } = fresh.invoke(&legs, BUDGET).unwrap() else { panic!() };
    assert!(hips[0] - hips[1] < cold[0] - cold[1]);
    let look = View::Graph { here: 0, distress: false, exits: vec![
        Exit { action: 1, destination: 1, cue: 0.9 }, Exit { action: 2, destination: 2, cue: 0.0 }] };
    assert_eq!(agent.invoke(&look, BUDGET), Ok(Command::Take(1)));
}

#[test]
fn quadruped_corrects_front_and_rear_targets_in_opposite_directions() {
    let mut agent = exploration_role(Gait::default());
    let view = |pitch| View::Legs { time: 0.0, pitch, pitch_rate: 0.0, slip: 0.0 };
    let Command::Joints { knees: level, .. } = agent.invoke(&view(0.0), BUDGET).unwrap() else { panic!() };
    let Command::Joints { knees: tilted, .. } = agent.invoke(&view(0.3), BUDGET).unwrap() else { panic!() };
    assert!(tilted[0] > level[0] && tilted[2] < level[2]);
    assert_eq!(agent.invoke(&view(f64::NAN), BUDGET), Err(Failure::NoVerifiedCandidate));
}

#[test]
fn observed_distress_changes_the_next_edge_on_the_same_map() {
    let mut agent = exploration_role(Gait::default());
    let frame = |distress| View::Graph { here: 1, distress, exits: vec![
        Exit { action: 1, destination: 4, cue: 0.9 }, Exit { action: 2, destination: 5, cue: 0.5 }] };
    assert_eq!(agent.invoke(&frame(false), BUDGET), Ok(Command::Take(1)));
    assert_eq!(agent.invoke(&frame(true), BUDGET), Ok(Command::Take(2)));
}
