use neuromod_contract_study::{Budget, Cascade, Failure, Module, Specialist};
use neuromod_contract_study::role::{Occupant, Profile, Role};

#[test]
fn replacing_a_leaf_keeps_the_parent_and_the_default_learned_state() {
    let profile = |name: &str| Profile { model: name.into(), weights_bytes: 0 };
    let mut count = 0;
    let small = Occupant::new(profile("small"), Specialist(move |_: &()| { count += 1; count }));
    let large = Occupant::new(profile("large"), Specialist(|_: &()| 10));
    let role = Role::new("counter", 1.try_into().unwrap(), small);
    let mut parent = Cascade::new(vec![Box::new(role.clone())], |_: &(), _: &i32| true);
    let b = Budget { depth: 2, tokens: 20, latency_ms: 100 };
    assert_eq!(parent.invoke(&(), b), Ok(1));
    let saved = role.replace(large).ok().unwrap();
    assert_eq!(role.profile().unwrap().model, "large");
    assert_eq!(parent.invoke(&(), b), Ok(10));
    assert!(role.replace(saved).is_ok());
    assert_eq!(parent.invoke(&(), b), Ok(2));
    assert_eq!((role.id(),role.order()), ("counter", 1));
    assert_eq!(parent.invoke(&(), Budget { depth: 0, ..b }), Err(Failure::BudgetExhausted));
}
