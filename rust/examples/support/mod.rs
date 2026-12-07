use std::{env, io::Write, process::{Command, Stdio}};
use neuromod_contract_study::{Budget, Failure, Module};
use neuromod_contract_study::role::{Occupant, Profile, Role};

pub struct Case {
    pub name: &'static str,
    pub prompt: String,
    pub expected: char,
}

struct Reply { model: String, choice: char, tokens: u64 }
struct Local { model: String, port: u16 }

impl Module<String, Reply> for Local {
    fn invoke(&mut self, prompt: &String, budget: Budget) -> Result<Reply, Failure> {
        let fail = |_| Failure::BackendUnavailable;
        let mut child = Command::new("python3")
            .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/../study/models/bridge.py"))
            .args([self.port.to_string(), self.model.clone(), budget.tokens.to_string(), budget.latency_ms.to_string()])
            .stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().map_err(fail)?;
        child.stdin.take().unwrap().write_all(prompt.as_bytes()).map_err(fail)?;
        let result = child.wait_with_output().map_err(fail)?;
        if !result.status.success() { return Err(Failure::BackendUnavailable); }
        let text = String::from_utf8(result.stdout).map_err(|_| Failure::BackendUnavailable)?;
        let parts: Vec<_> = text.trim().split('\t').collect();
        match parts.as_slice() {
            [id, decision @ ("A" | "B"), tokens] if *id == self.model => Ok(Reply {
                model: id.to_string(), choice: decision.chars().next().unwrap(),
                tokens: tokens.parse().map_err(|_| Failure::BackendUnavailable)?,
            }),
            _ => Err(Failure::BackendUnavailable),
        }
    }
}

type Seat = Role<String, Reply>;

fn load(larger: bool) -> Occupant<String, Reply> {
    let prefix = if larger { "LARGE" } else { "DEFAULT" };
    let var = |key| env::var(format!("NEUROMOD_{prefix}_{key}")).expect("use study/models/run.py");
    let model = var("MODEL");
    Occupant::new(Profile { model: model.clone(), weights_bytes: var("BYTES").parse().unwrap() },
                  Local { model, port: var("PORT").parse().unwrap() })
}

struct Level { seat: Seat, child: Option<Box<Level>> }

impl Module<String, Vec<Reply>> for Level {
    fn invoke(&mut self, task: &String, mut budget: Budget) -> Result<Vec<Reply>, Failure> {
        let mut trace = Vec::new();
        if let Some(child) = self.child.as_mut() {
            let allocation = budget.child().ok_or(Failure::BudgetExhausted)?;
            budget.tokens -= allocation.tokens;
            budget.latency_ms -= allocation.latency_ms;
            trace = child.invoke(task, allocation)?;
        }
        let prompt = match trace.last() {
            None => format!("{task}\nChoose A or B."),
            Some(previous) => format!("{task}\nThe preceding module chose {}. Review that choice and give your own answer, A or B.", previous.choice),
        };
        trace.push(self.seat.invoke(&prompt, budget)?);
        Ok(trace)
    }
}

/// Build the hierarchy once. Replace each occupant separately, then restore all defaults.
pub fn run(cases: &[Case]) {
    let mode = env::var("NEUROMOD_MODE").unwrap_or_else(|_| "small".to_owned());
    let phases: &[usize] = match mode.as_str() {
        "small" => &[0],
        "large" => &[3],
        "matrix" => &[0, 1, 2, 3, 4],
        _ => panic!("unknown model configuration"),
    };
    let mut tree = None;
    let mut seats = Vec::new();
    for (n, id) in ["specialist", "reviewer", "coordinator"].iter().enumerate() {
        let seat = Role::new(id, ((n + 1) as u8).try_into().unwrap(), load(mode == "large"));
        seats.push(seat.clone());
        tree = Some(Box::new(Level { seat, child: tree }));
    }
    let mut root = tree.unwrap();
    let mut saved = Vec::new();
    for &phase in phases {
        if mode == "matrix" && (1..=3).contains(&phase) {
            saved.push(seats[phase - 1].replace(load(true)).ok().expect("role busy"));
        } else if phase == 4 {
            for (seat, default) in seats.iter().zip(saved.drain(..)) {
                assert!(seat.replace(default).is_ok());
            }
        }
        for case in cases {
            let trace = root.invoke(&case.prompt, Budget { depth: 3, tokens: 128, latency_ms: 120_000 }).expect("hierarchy call failed");
            for (seat, reply) in seats.iter().zip(trace.iter()) {
                let profile = seat.profile().unwrap();
                assert_eq!(profile.model, reply.model);
                println!("{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                         phase, case.name, seat.order(), seat.id(), reply.model, profile.weights_bytes,
                         reply.choice, case.expected, reply.tokens);
            }
        }
    }
}
