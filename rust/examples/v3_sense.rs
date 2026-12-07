use neuromod_contract_study::v3::senses::NumericalSense;
use std::io::{self, BufRead};

fn main() {
    let mut sense = NumericalSense::<4>::default();
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let mut values = line.split_whitespace();
        let class = values.next().unwrap();
        let triple = std::array::from_fn(|_| values.next().unwrap().parse().unwrap());
        assert!(values.next().is_none());
        if class == "?" {
            match sense.recognize(triple) {
                Some(label) => println!("{label}"),
                None => println!("ABSTAIN"),
            }
        } else {
            assert!(sense.observe(class.parse().unwrap(), triple));
        }
    }
}
