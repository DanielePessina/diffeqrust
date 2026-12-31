//! One case of the quick benchmark, in a process of its own so that its instructions can be counted. Used by bench/quick.py.
//! Arguments: problem, method, rtol, how often to solve, and the file with the accurate solution.
//! The method `reference` writes that file. `lanes` is Rodas5P for four systems at once, for batches only.

use bde::{Crossing, Method, Options, Problem, Report, Saves, Status, Stiff, integrate, solve_batch_with};
use std::error::Error;
use std::process::ExitCode;
use std::time::Instant;
use std::{env, fs};

/// What `one` and `many` share. `reference` and `lanes` are the two names that are not those of a method.
struct Setup {
    method: Method,
    reference: bool,
    lanes: bool,
    rtol: f64,
    repeats: usize,
    file: String,
}

/// The states at the end, of all systems one after another, and the work it took.
#[derive(Default)]
struct Outcome {
    y: Vec<f64>,
    steps: usize,
    rejected: usize,
    factorisations: usize,
    evals: usize,
    events: usize,
    bad: usize,
}

impl Outcome {
    fn add(&mut self, r: Report, y: &[f64]) {
        self.y.extend_from_slice(y);
        self.steps += r.accepted;
        self.rejected += r.rejected;
        self.factorisations += r.factorisations;
        self.evals += r.evals;
        self.events += r.events;
        self.bad += usize::from(r.status != Status::Success);
    }
}

/// Height and speed of a ball that loses a fifth of its speed at each bounce.
struct Ball;

impl Problem for Ball {
    fn size(&self) -> usize {
        2
    }
    fn autonomous(&self) -> bool {
        true
    }
    fn rhs(&mut self, _t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = y[1];
        out[1] = -9.81;
    }
    fn events(&self) -> usize {
        1
    }
    fn event(&mut self, _t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = y[0];
    }
    fn crossing(&self, _i: usize) -> Crossing {
        Crossing::Down
    }
    fn on_event(&mut self, _i: usize, _t: f64, y: &mut [f64]) -> bool {
        y[0] = 0.0;
        y[1] *= -0.8;
        true
    }
}

impl Setup {
    fn new(method: &str, rtol: &str, repeats: &str, file: &str) -> Result<Setup, Box<dyn Error>> {
        let (reference, lanes) = (method == "reference", method == "lanes");
        let name = match method {
            "reference" => "radau5",
            "lanes" => "rodas5p",
            _ => method,
        };
        let method = Method::named(name).ok_or_else(|| format!("there is no method `{name}`"))?;
        Ok(Setup { method, reference, lanes, rtol: rtol.parse()?, repeats: repeats.parse()?, file: file.to_owned() })
    }

    /// `floor` is the size at which a state starts to matter.
    fn options(&self, floor: f64) -> Options<'static> {
        Options { rtol: self.rtol, atol: floor * self.rtol, ..Default::default() }
    }

    fn one(&self, mut p: impl Problem, start: &[f64], t1: f64, floor: f64) -> Result<(), Box<dyn Error>> {
        let mut w = Stiff::new(&p);
        let o = self.options(floor);
        let mut best = f64::INFINITY;
        let mut last = Outcome::default();
        for _ in 0..self.repeats {
            let mut y = start.to_vec();
            let mut none = Saves::none();
            let began = Instant::now();
            let r = integrate(self.method, &mut p, &mut y, 0.0, t1, o, &mut w, &mut none);
            best = best.min(began.elapsed().as_secs_f64());
            last = Outcome::default();
            last.add(r, &y);
        }
        self.finish(&last, best, floor)
    }

    /// The same for a batch of `count` systems.
    fn many<P: Problem + Send>(
        &self,
        count: usize,
        system: impl Fn(usize) -> (P, Vec<f64>) + Sync,
        t1: f64,
        floor: f64,
    ) -> Result<(), Box<dyn Error>> {
        let mut w = Stiff::new(&system(0).0);
        let o = self.options(floor);
        let mut best = f64::INFINITY;
        let mut last = Outcome::default();
        for _ in 0..self.repeats {
            let began = Instant::now();
            let all = solve_batch_with(self.lanes, self.method, count, &system, 0.0, t1, o, &mut w, &[]);
            best = best.min(began.elapsed().as_secs_f64());
            last = Outcome::default();
            for s in &all {
                last.add(s.report, &s.y);
            }
        }
        self.finish(&last, best, floor)
    }

    /// Prints a line of JSON, or writes the reference.
    fn finish(&self, last: &Outcome, best: f64, floor: f64) -> Result<(), Box<dyn Error>> {
        if self.reference {
            let bytes: Vec<u8> = last.y.iter().flat_map(|v| v.to_le_bytes()).collect();
            return Ok(fs::write(&self.file, bytes)?);
        }
        let raw = fs::read(&self.file)?;
        let (numbers, _) = raw.as_chunks::<8>();
        let mut error = if raw.len() == 8 * last.y.len() { 0.0f64 } else { f64::INFINITY };
        for (y, exact) in last.y.iter().zip(numbers) {
            let exact = f64::from_le_bytes(*exact);
            error = error.max((y - exact).abs() / (floor + exact.abs()));
        }
        let Outcome { steps, rejected, factorisations, evals, events, bad, .. } = last;
        println!(
            "{{\"steps\": {steps}, \"rejected\": {rejected}, \"factorisations\": {factorisations}, \"evaluations\": {evals}, \
             \"events\": {events}, \"failed\": {bad}, \"error\": {error:?}, \"seconds\": {best:?}}}"
        );
        Ok(())
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    let [problem, method, rtol, repeats, file, more @ ..] = &args[..] else {
        println!("problem method rtol repeats reference [network file]");
        return Ok(());
    };
    let a = Setup::new(method, rtol, repeats, file)?;
    match problem.as_str() {
        "robertson" => a.one(models::Robertson, &[1.0, 0.0, 0.0], 1e4, 1e-6),
        "ball" => a.one(Ball, &[1.0, 0.0], 2.5, 1.0),
        "bruss2048" => {
            let p = models::Brusselator::new(32);
            a.one(p, &p.start(), 10.0, 1.0)
        }
        "foodweb" => {
            let p = models::FoodWeb::new(20);
            let start = p.start();
            a.one(p, &start, 0.01, 1.0)
        }
        "dosing" => a.many(256, models::dosing, 336.0, 1e-2),
        _ => {
            let network = more.first().ok_or("this problem needs a network file")?;
            let p = models::Network::read(&fs::read_to_string(network)?)?;
            let start = p.start();
            a.one(p, &start, 10.0, 1.0)
        }
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
