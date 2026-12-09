//! Line-oriented adapter for the archived Python simulators. One process owns one resident.
use neuromod_contract_study::{Budget, Module};
use neuromod_contract_study::v4::*;
use std::io::{self, BufRead, Write};
use std::str::{FromStr, SplitWhitespace};

fn field<T: FromStr>(words: &mut SplitWhitespace<'_>) -> T {
    words.next().and_then(|w| w.parse().ok()).expect("missing or invalid field")
}

fn place(word: &str) -> Place {
    match word {
        "library" => Place::Library, "music_studio" => Place::Studio,
        "chat_room:philosophy" => Place::Philosophy, "gallery" => Place::Gallery,
        _ => Place::Other,
    }
}

fn parse(line: &str) -> View {
    let mut words = line.split_whitespace();
    let view = match words.next() {
        Some("legs") => View::Legs { time: field(&mut words), pitch: field(&mut words),
            pitch_rate: field(&mut words), slip: field(&mut words) },
        Some("graph") => {
            let here = field(&mut words);
            let distress = field(&mut words);
            let exits = (0..field::<usize>(&mut words)).map(|_| Exit {
                action: field(&mut words), destination: field(&mut words), cue: field(&mut words),
            }).collect();
            View::Graph { here, exits, distress }
        }
        Some("room") => {
            let here = field(&mut words);
            let current = place(words.next().unwrap());
            let signal = RoomSignal { rgb: std::array::from_fn(|_| field(&mut words)),
                spin: field(&mut words), tempo: field(&mut words), has_insight: field(&mut words) };
            let pending = (0..field::<usize>(&mut words)).map(|_| place(words.next().unwrap())).collect();
            let lanes = (0..field::<usize>(&mut words))
                .map(|_| (field(&mut words), place(words.next().unwrap()))).collect();
            View::Room { here, place: current, pending, lanes, signal }
        }
        Some("ocean") => {
            let here = (field(&mut words), field(&mut words));
            let echoes = (0..field::<usize>(&mut words)).map(|_| Echo {
                point: (field(&mut words), field(&mut words)), anomaly: field(&mut words), reef: field(&mut words)
            }).collect();
            View::Ocean { here, echoes }
        }
        Some("leave") => View::Leave { adversity: field(&mut words) },
        _ => panic!("unknown observation type"),
    };
    assert!(words.next().is_none(), "extra fields");
    view
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let gait = match args.as_slice() {
        [] => Gait::default(),
        [flag, cadence, center] if flag == "--gait" =>
            Gait { cadence_hz: cadence.parse().unwrap(), hip_center: center.parse().unwrap() },
        _ => panic!("usage: v4_explore [--gait CADENCE_HZ HIP_CENTER]"),
    };
    let mut role = exploration_role(gait);
    let budget = Budget { depth: 0, tokens: 1, latency_ms: 1000 };
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let cmd = role.invoke(&parse(&line.unwrap()), budget).expect("invalid frame");
        match cmd {
            Command::Take(id) => writeln!(out, "take {id}"),
            Command::Glide((x,y)) => writeln!(out, "glide {x} {y}"),
            Command::Probe => writeln!(out, "probe"),
            Command::Wait => writeln!(out, "wait"),
            Command::Logged(body) => writeln!(out, "logged {body:?}"),
            Command::Express { rgb: [r,g,b], spin, tempo, intent } =>
                writeln!(out, "express {r} {g} {b} {spin} {tempo} {intent}"),
            Command::Joints { hips, knees } => {
                write!(out, "joints").unwrap();
                for x in hips.into_iter().chain(knees) { write!(out, " {x}").unwrap(); }
                writeln!(out)
            }
        }.unwrap();
        out.flush().unwrap();
    }
}
