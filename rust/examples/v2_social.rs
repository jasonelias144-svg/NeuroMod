//! Receipts are solicited from a local observer only after a claim is queued.
use std::io::{self, BufRead, Write};
use neuromod_contract_study::{Budget, Specialist};
use neuromod_contract_study::v2::society::{Claim, SocialMemory};

fn main() -> io::Result<()> {
    let stdin = io::stdin();
    let mut input = stdin.lock().lines();
    let mut output = io::stdout().lock();
    let budget = Budget { depth: 2, latency_ms: 1000, tokens: 50 };
    let mut memory = SocialMemory::new(32);
    while let Some(line) = input.next() {
        let line = line?;
        let fields: Vec<_> = line.split_whitespace().collect();
        match fields.as_slice() {
            ["claim", peer, domain, stage, action] => {
                memory.receive(Claim { peer: peer.parse().unwrap(), domain: domain.parse().unwrap(),
                                       stage: stage.parse().unwrap(), action: action.parse().unwrap() });
            }
            ["action", domain, stage] => {
                let action = memory.action(domain.parse().unwrap(), stage.parse().unwrap());
                writeln!(output, "{}", action.map_or_else(|| "-".to_owned(), |a| a.to_string()))?;
            }
            ["verify"] => {
                let mut probe = Specialist(|c: &Claim| {
                    writeln!(output, "probe {} {} {}", c.domain, c.stage, c.action).unwrap();
                    output.flush().unwrap();
                    let reply = input.next().expect("observer closed").expect("observer I/O failed");
                    let (next, hazard) = reply.split_once(' ').expect("expected next stage and hazard");
                    c.stage.checked_add(1) == Some(next.parse::<u16>().expect("invalid stage"))
                        && hazard == "safe"
                });
                let result = memory.verify_next(&mut probe, budget).unwrap();
                writeln!(output, "{}", match result {
                    Some((_, true)) => "accepted", Some((_, false)) => "rejected", None => "empty",
                })?;
            }
            _ => panic!("unknown social replay input"),
        }
        output.flush()?;
    }
    Ok(())
}
