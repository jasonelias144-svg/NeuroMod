mod support;
use neuromod_contract_study::v3::planner::{next, Action, Decision};
use support::Case;

fn main() {
    // With only one tick of lookahead, choose the member of the offered pair
    // whose prerequisites hold and whose effects complete the active goal.
    let actions = [Action { id: 0, requires: 1, provides: 4 },
                   Action { id: 1, requires: 2, provides: 4 }];
    let mut cases = Vec::new();
    for (name, inventory, resource) in [("solar", 1, "sunlight"), ("thermal", 2, "geothermal heat")] {
        let Decision::Act(action) = next(inventory, 4, &actions, 1, false) else { panic!("unreachable goal") };
        cases.push(Case { name, expected: ['A','B'][usize::from(action)],
            prompt: format!("Power the beacon now. The only available resource is {resource}. A = use the solar array, which requires sunlight. B = use the thermal converter, which requires geothermal heat. Choose the action whose requirement is satisfied.") });
    }
    support::run(&cases);
}
