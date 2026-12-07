//! Controlled working-memory experiment driven by the archived Python maze.
use neuromod_contract_study::{Budget, Failure, Module};
use std::io::{self, BufRead, Write};

#[derive(Clone, Copy)]
enum Observation {
    Cue(usize),
    Corridor,
    Junction,
}

type Input = (Observation, usize);
// The second field is the remembered cue, or 0 when none is available.
// The two cue IDs are arbitrary. Neither carries a preferred action.

#[derive(Default)]
struct Policy {
    counts: [[u32; 2]; 3],
    reward: [[i64; 2]; 3],
    training: bool,
    pending: Option<(usize, usize)>,
}

impl Module<Input, usize> for Policy {
    fn invoke(&mut self, &(observation, memory): &Input, _: Budget) -> Result<usize, Failure> {
        if !matches!(observation, Observation::Junction) {
            return Ok(0); // Both experimental conditions walk the corridor identically.
        }
        let counts = self.counts[memory];
        let scores = self.reward[memory];
        let arm = if let Some(untried) = counts.iter().position(|&n| n == 0).filter(|_| self.training) {
            untried
        } else {
            let means = [0, 1].map(|i| scores[i] as f64 / f64::from(counts[i].max(1)));
            usize::from(means[1] > means[0])
        };
        if self.training {
            self.pending = Some((memory, arm));
        }
        Ok(arm + 1)
    }
}

impl Policy {
    fn finish(&mut self, reward: i64) {
        if let Some((memory, arm)) = self.pending.take() {
            self.counts[memory][arm] += 1;
            self.reward[memory][arm] += reward;
        }
    }
}

#[derive(Default)]
struct CueMemory {
    leaf: Policy,
    cue: usize,
}

impl Module<Input, usize> for CueMemory {
    fn invoke(&mut self, &(observation, _): &Input, budget: Budget) -> Result<usize, Failure> {
        let child = budget.child().ok_or(Failure::BudgetExhausted)?;
        if let Observation::Cue(id) = observation {
            self.cue = id;
        }
        self.leaf.invoke(&(observation, self.cue), child)
    }
}

fn main() -> io::Result<()> {
    let memory = match std::env::args().nth(1).as_deref() {
        Some("memory") => true,
        Some("stateless") => false,
        _ => panic!("choose memory or stateless"),
    };
    let mut model = CueMemory::default();
    model.leaf.training = true;
    let budget = Budget { depth: 1, latency_ms: 1000, tokens: 50 };
    let mut output = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let observation = match line?.as_str() {
            "evaluate" => {
                model.leaf.training = false;
                continue;
            }
            result @ ("win" | "lose") => {
                model.leaf.finish(if result == "win" { 1 } else { -1 });
                model.cue = 0;
                continue;
            }
            "CUE_L" => Observation::Cue(1),
            "CUE_R" => Observation::Cue(2),
            "CORRIDOR" => Observation::Corridor,
            "JUNCTION" => Observation::Junction,
            other => panic!("unexpected maze observation {other:?}"),
        };
        let agent: &mut dyn Module<Input, usize> = if memory { &mut model } else { &mut model.leaf };
        let action = agent.invoke(&(observation, 0), budget).expect("one delegation is available");
        writeln!(output, "{action}")?;
        output.flush()?;
    }
    Ok(())
}
