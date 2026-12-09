//! A small resident that can operate four simulated bodies through one office.
use crate::role::{Occupant, Profile, Role};
use crate::{Budget, Failure, Module};
use std::collections::VecDeque;
use std::f64::consts::TAU;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Body { Navigator, Sphere, Manta, Quadruped }

#[derive(Clone, Copy, Debug)]
pub struct Exit {
    pub action: i32,
    pub destination: i32,
    pub cue: f64,
}

pub type Point = (i32, i32);

#[derive(Clone, Copy, Debug)]
pub struct Echo {
    pub point: Point,
    pub anomaly: f64,
    pub reef: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place { Library, Studio, Philosophy, Gallery, Other }

#[derive(Clone, Copy, Debug)]
pub struct RoomSignal {
    pub rgb: [f64; 3],
    pub spin: f64,
    pub tempo: f64,
    pub has_insight: bool,
}

#[derive(Debug)]
pub enum View {
    Graph { here: i32, exits: Vec<Exit>, distress: bool },
    Room { here: i32, place: Place, pending: Vec<Place>, lanes: Vec<(i32, Place)>, signal: RoomSignal },
    Ocean { here: Point, echoes: Vec<Echo> },
    Legs { time: f64, pitch: f64, pitch_rate: f64, slip: f64 },
    /// A measured episode summary. Local coordinates expire at this boundary.
    Leave { adversity: f64 },
}

#[derive(Debug, PartialEq)]
pub enum Command {
    Take(i32),
    Express { rgb: [f64; 3], spin: f64, tempo: f64, intent: &'static str },
    Probe,
    Glide(Point),
    Joints { hips: [f64; 4], knees: [f64; 4] },
    Wait,
    Logged(Body),
}

fn remember<T>(queue: &mut VecDeque<T>, value: T, capacity: usize) {
    if queue.len() == capacity { queue.pop_front(); }
    queue.push_back(value);
}

/// Two gait parameters selected using the nominal simulated track.
#[derive(Clone, Copy)]
pub struct Gait {
    pub cadence_hz: f64,
    pub hip_center: f64,
}

impl Default for Gait {
    fn default() -> Self { Self { cadence_hz: 3.0, hip_center: 0.5 } }
}

#[derive(Default)]
pub struct Explorer {
    gait: Gait,
    body: Option<Body>,
    visits: VecDeque<i32>,
    recent_edges: VecDeque<i32>,
    discouraged: VecDeque<i32>,
    chart: VecDeque<Echo>,
    covered: VecDeque<Point>,
    explored: VecDeque<Point>,
    /// The last four completed episodes across all bodies.
    lessons: VecDeque<(Body, f64)>,
}

impl Explorer {
    fn enter(&mut self, body: Body) {
        if self.body != Some(body) {
            self.body = Some(body);
            self.visits.clear();
            self.recent_edges.clear();
            self.discouraged.clear();
            self.chart.clear();
            self.covered.clear();
            self.explored.clear();
        }
    }

    fn caution(&self) -> f64 {
        self.lessons.back().map_or(0.0, |(_, adversity)| *adversity)
    }

    fn travel(&mut self, here: i32, exits: &[Exit]) -> Command {
        remember(&mut self.visits, here, 48);
        let score = |e: &Exit| {
            let visits = self.visits.iter().filter(|&&id| id == e.destination).count();
            let setbacks = self.discouraged.iter().filter(|&&id| id == e.action).count();
            e.cue - (1.0 + self.caution()) * visits as f64 - 2.0 * setbacks as f64
        };
        exits.iter().filter(|e| e.cue.is_finite())
            .max_by(|a,b| score(a).total_cmp(&score(b)).then_with(|| b.action.cmp(&a.action)))
            .map_or(Command::Wait, |e| Command::Take(e.action))
    }

    fn survey(&mut self, here: Point, echoes: &[Echo]) -> Command {
        remember(&mut self.explored, here, 48);
        for &echo in echoes.iter().filter(|e| e.anomaly.is_finite()) {
            if echo.anomaly >= 0.7 && self.chart.iter().any(|old|
                old.point == echo.point && old.anomaly <= 0.25) {
                self.covered.retain(|&point| point != echo.point);
            }
            self.chart.retain(|e| e.point != echo.point);
            remember(&mut self.chart, echo, 48);
        }
        let distance = |p: Point| i64::from(p.0.abs_diff(here.0)) + i64::from(p.1.abs_diff(here.1));
        if self.chart.iter().any(|e| distance(e.point) <= 1 && !e.reef &&
            e.anomaly >= 0.5 && !self.covered.contains(&e.point)) {
            for e in self.chart.iter().filter(|e| distance(e.point) <= 1) {
                if !self.covered.contains(&e.point) { remember(&mut self.covered, e.point, 48); }
            }
            return Command::Probe;
        }
        let score = |e: &Echo| {
            let visits = self.explored.iter().filter(|&&p| p == e.point).count();
            e.anomaly - 2.0 * visits as f64 - 0.75 * f64::from(self.covered.contains(&e.point))
        };
        self.chart.iter().filter(|e| distance(e.point) == 1 && !e.reef)
            .max_by(|a,b| score(a).total_cmp(&score(b)).then_with(|| b.point.cmp(&a.point)))
            .map_or(Command::Wait, |e| Command::Glide((e.point.0 - here.0, e.point.1 - here.1)))
    }
}

impl Module<View, Command> for Explorer {
    fn invoke(&mut self, view: &View, budget: Budget) -> Result<Command, Failure> {
        if budget.latency_ms == 0 || budget.tokens == 0 { return Err(Failure::BudgetExhausted); }
        let command = match view {
            View::Graph { here, exits, distress } => {
                self.enter(Body::Navigator);
                if *distress {
                    for &edge in self.recent_edges.iter().rev().take(3) {
                        remember(&mut self.discouraged, edge, 48);
                    }
                }
                let choice = self.travel(*here, exits);
                if let Command::Take(edge) = choice { remember(&mut self.recent_edges, edge, 3); }
                choice
            }
            View::Room { here, place, pending, lanes, signal } => {
                self.enter(Body::Sphere);
                let ready = |p: &Place| *p != Place::Other && pending.contains(p) && (*p != Place::Philosophy || signal.has_insight);
                if ready(place) {
                    let intent = if *place == Place::Library { "read" } else if *place == Place::Studio { "compose" }
                                 else if signal.has_insight { "share_insight" } else { "discuss" };
                    Command::Express { rgb: signal.rgb, spin: signal.spin,
                        tempo: if *place == Place::Studio { signal.tempo } else { 0.0 }, intent }
                } else {
                    let exits: Vec<_> = lanes.iter().map(|&(id, p)| Exit {
                        action: id, destination: id, cue: if ready(&p) { 4.0 } else { 0.0 },
                    }).collect();
                    self.travel(*here, &exits)
                }
            }
            View::Ocean { here, echoes } => {
                self.enter(Body::Manta);
                self.survey(*here, echoes)
            }
            View::Legs { time, pitch, pitch_rate, slip } => {
                if ![time, pitch, pitch_rate, slip].iter().all(|v| v.is_finite()) {
                    return Err(Failure::NoVerifiedCandidate);
                }
                self.enter(Body::Quadruped);
                let period = self.gait.cadence_hz.recip();
                let phase = time.rem_euclid(period) * self.gait.cadence_hz * TAU;
                let swing = 0.45 / (1.0 + 0.2 * slip.clamp(0.0, 2.0) + 0.15 * self.caution());
                let correct = (0.7 * pitch + 0.12 * pitch_rate).clamp(-0.35, 0.35);
                let signs = [1.0, -1.0, -1.0, 1.0];
                let hips = signs.map(|s| self.gait.hip_center + swing * s * phase.sin());
                let knees = std::array::from_fn(|leg| {
                    let lift = (signs[leg] * phase.cos()).max(0.0);
                    -0.60 - 0.62 * lift + if leg < 2 { correct } else { -correct }
                });
                Command::Joints { hips, knees }
            }
            View::Leave { adversity } => {
                if !adversity.is_finite() { return Err(Failure::NoVerifiedCandidate); }
                let body = self.body.take().ok_or(Failure::NoVerifiedCandidate)?;
                remember(&mut self.lessons, (body, adversity.clamp(0.0, 1.0)), 4);
                Command::Logged(body)
            }
        };
        Ok(command)
    }
}

pub fn exploration_role(gait: Gait) -> Role<View, Command> {
    assert!((0.5..=5.0).contains(&gait.cadence_hz) && (-0.5..=0.5).contains(&gait.hip_center));
    let profile = Profile { model: "local-embodied-explorer".into(), weights_bytes: 0 };
    Role::order_one("embodied-exploration", Occupant::new(profile, Explorer { gait, ..Explorer::default() }))
}
