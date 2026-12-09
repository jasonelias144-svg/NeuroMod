//! Line-oriented observation interface used by the archived-world replay.
use std::io::{self, BufRead, Write};
use neuromod_contract_study::{Budget, Module};
use neuromod_contract_study::v2::cognition::{Resident, Scene};

fn main() -> io::Result<()> {
    let mut resident = Resident::new(4, 48);
    let mut stdout = io::stdout().lock();
    let budget = Budget { depth: 1, latency_ms: 1000, tokens: 50 };
    for line in io::stdin().lock().lines() {
        let line = line?;
        let fields: Vec<_> = line.split('\t').collect();
        match fields.as_slice() {
            ["associate", sector, kind, cues] => {
                assert!(resident.associate(sector.parse().unwrap(), kind,
                    cues.split_whitespace().map(str::to_owned).collect()));
            }
            ["outcome", kind] => resident.record_outcome(kind),
            ["scene", warnings, ticks @ ..] => {
                let scene = Scene {
                    warnings: warnings.split_whitespace().map(|s| s.parse().unwrap()).collect(),
                    ticks: ticks.iter().map(|t| t.split_whitespace().map(str::to_owned).collect()).collect(),
                };
                let advice = resident.invoke(&scene, budget).unwrap();
                let show = |s: Option<usize>| s.map_or_else(|| "-".to_owned(), |s| s.to_string());
                writeln!(stdout, "{}\t{}\t{}\t{}", resident.purpose.tag(),
                         show(advice.suggested), show(advice.chosen), advice.vetoed)?;
                stdout.flush()?;
            }
            _ => panic!("unknown experiment input"),
        }
    }
    Ok(())
}
