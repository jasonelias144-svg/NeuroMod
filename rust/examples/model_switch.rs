mod support;
use support::Case;

fn main() {
    let cases: Vec<_> = [("left-cue", "LEFT", 'A'), ("right-cue", "RIGHT", 'B')]
        .into_iter().map(|(name, cue, expected)| Case {
            name, expected, prompt: format!("At the maze entrance the sign said {cue}. You have reached the fork. Follow the remembered sign. A = turn LEFT. B = turn RIGHT."),
        }).collect();
    support::run(&cases);
}
