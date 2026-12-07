//! Read the current facts, goal, recall availability and external action operators.
use std::io::{self, Read};
use neuromod_contract_study::v3::planner::{next, Action, Decision};

fn main() {
    let mut request = String::new();
    io::stdin().read_to_string(&mut request).unwrap();
    let mut lines = request.lines().map(|line| line.split_whitespace()
        .map(|x| x.parse::<u16>().expect("unsigned mask or action ID")).collect::<Vec<_>>());
    let head = lines.next().expect("missing request");
    let [facts, goal, memory] = head[..] else { panic!("invalid header") };
    let actions: Vec<_> = lines.map(|row| {
        let [id, requires, provides] = row[..] else { panic!("invalid operator") };
        Action { id, requires, provides }
    }).collect();
    match next(facts, goal, &actions, 16, memory != 0) {
        Decision::Act(id) => println!("{id}"),
        Decision::ReviewMemory => println!("REVIEW"),
        Decision::Done => println!("DONE"),
        Decision::Abstain => println!("ABSTAIN"),
    }
}
