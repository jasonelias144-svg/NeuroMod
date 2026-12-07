use neuromod_contract_study::{Budget, Cascade, Failure, Module, Specialist};
use std::{cell::RefCell, rc::Rc};

fn budget() -> Budget {
    Budget { depth: 4, latency_ms: 1000, tokens: 500 }
}

#[test]
fn shared_reference_probes() {
    let cases = include_str!("../../study/v01/cascade.tsv");
    for line in cases.lines().skip(1) {
        let fields: Vec<_> = line.split('\t').collect();
        let input = fields[1].parse::<i32>().unwrap();
        let target = fields[2].parse::<i32>().unwrap();
        let budget = Budget {
            depth: fields[3].parse().unwrap(),
            latency_ms: fields[4].parse().unwrap(),
            tokens: fields[5].parse().unwrap(),
        };
        let mut root = Cascade::new(
            vec![Box::new(Specialist(|v: &i32| v + 1)), Box::new(Specialist(|v: &i32| v * 2))],
            move |_: &i32, answer: &i32| *answer == target,
        );
        let expected = match fields[8] {
            "ok" => Ok(fields[9].parse().unwrap()),
            "exhausted" => Err(Failure::BudgetExhausted),
            "unverified" => Err(Failure::NoVerifiedCandidate),
            status => panic!("unknown expected status {status}"),
        };
        assert_eq!(root.invoke(&input, budget), expected, "{}", fields[0]);
    }
}

#[test]
fn a_group_can_be_a_child_and_remember_which_peer_succeeded() {
    let attempts = Rc::new(RefCell::new(Vec::new()));
    let leaf = |name, answer| -> Box<dyn Module<(), i32>> {
        let log = Rc::clone(&attempts);
        Box::new(Specialist(move |_: &()| {
            log.borrow_mut().push(name);
            answer
        }))
    };
    let correct = |_: &(), answer: &i32| *answer == 2;
    let inner = Cascade::new(vec![leaf("a", 1), leaf("b", 2)], correct);
    let mut outer = Cascade::new(vec![Box::new(inner)], correct);
    assert_eq!(outer.invoke(&(), budget()), Ok(2));
    assert_eq!(outer.invoke(&(), budget()), Ok(2));
    assert_eq!(&*attempts.borrow(), &["a", "b", "b"]);
    assert_eq!(outer.invoke(&(), Budget { depth: 1, ..budget() }), Err(Failure::BudgetExhausted));
    assert_eq!(attempts.borrow().len(), 3);
}

#[test]
fn siblings_cannot_double_spend_the_parents_declared_allowance() {
    struct Meter(Rc<RefCell<Vec<Budget>>>);
    impl Module<(), ()> for Meter {
        fn invoke(&mut self, _: &(), b: Budget) -> Result<(), Failure> {
            self.0.borrow_mut().push(b);
            Ok(())
        }
    }
    let allocations = Rc::new(RefCell::new(Vec::new()));
    let leaves = (0..4).map(|_| Box::new(Meter(allocations.clone())) as Box<dyn Module<(), ()>>).collect();
    let mut root = Cascade::new(leaves, |_: &(), _: &()| false);
    assert_eq!(root.invoke(&(), budget()), Err(Failure::NoVerifiedCandidate));
    let observed = allocations.borrow();
    assert_eq!(observed.len(), 4);
    assert!(observed.iter().all(|a| a.depth == budget().depth - 1));
    assert!(observed.iter().map(|a| a.tokens).sum::<u64>() <= budget().tokens);
    assert!(observed.iter().map(|a| a.latency_ms).sum::<u64>() <= budget().latency_ms);
}
