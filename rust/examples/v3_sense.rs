use neuromod_contract_study::{Budget, Module};
use neuromod_contract_study::v3::senses::{numerical_role, NumericalReading};
use std::io::{self, BufRead};

fn main() {
    let mut sense = numerical_role();
    let budget = Budget { depth: 0, latency_ms: 1000, tokens: 1 };
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let mut values = line.split_whitespace();
        let class = values.next().unwrap();
        let triple = std::array::from_fn(|_| values.next().unwrap().parse().unwrap());
        assert!(values.next().is_none());
        let label = match class {
            "?" => None,
            supplied => Some(supplied.parse().expect("numerical class ID")),
        };
        let reply = sense.invoke(&NumericalReading { values: triple, label }, budget).unwrap();
        if label.is_none() {
            match reply {
                Some(label) => println!("{label}"),
                None => println!("ABSTAIN"),
            }
        } else {
            assert_eq!(reply, label, "training reading rejected");
        }
    }
}
