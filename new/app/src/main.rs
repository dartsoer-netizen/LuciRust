//! luci: runs a model on token ids and prints token ids and speed.

mod args;
mod error;
mod ffi;

use std::io::Write;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use args::{Args, USAGE};
use error::Error;
use ffi::Engine;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            // There is nowhere to report that stderr cannot be written.
            let _ = writeln!(std::io::stderr(), "luci: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), Error> {
    let args = Args::parse(std::env::args_os().skip(1))
        .map_err(|error| Error::new(format!("{error}\n{USAGE}")))?;
    let mut prompts = vec![args.prompt()?];
    prompts.extend(args.further_prompts()?);
    let start = Instant::now();
    let mut engine = Engine::open(
        args.model(),
        args.max_ctx(),
        args.max_chunk(),
        args.device(),
    )?;
    let load_time = start.elapsed();
    let single = prompts.len() == 1 && args.repeat() == 1;
    if !single {
        let seconds = load_time.as_secs_f64();
        writeln!(std::io::stderr(), "load: {seconds:.3} s")?;
    }
    for (prompt_number, prompt) in (1..).zip(&prompts) {
        for repeat in 1..=args.repeat() {
            let label = if single {
                Label::Single
            } else {
                Label::Numbered {
                    prompt: prompt_number,
                    repeat,
                }
            };
            Generation::run(&mut engine, prompt, args.n_predict())?.report(&label)?;
        }
    }
    Ok(())
}

/// What the lines of one run start with.
enum Label {
    /// The only run of the process: nothing.
    Single,
    /// One of several runs, both counted from 1.
    Numbered { prompt: usize, repeat: usize },
}

impl std::fmt::Display for Label {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Label::Single => Ok(()),
            Label::Numbered { prompt, repeat } => {
                write!(formatter, "prompt {prompt} run {repeat} ")
            }
        }
    }
}

/// The tokens of one run and how long they took.
struct Generation {
    tokens: Vec<i32>,
    prompt: Speed,
    decode: Speed,
    steps: DecodeSteps,
}

/// The decode time, split at the end of the first step.
enum DecodeSteps {
    /// One token was asked for, it came with the prompt.
    None,
    Taken {
        first: Duration,
        rest: Speed,
    },
}

impl Generation {
    /// Takes the prompt and generates `count` tokens. The first one comes with
    /// the prompt and counts to its time.
    fn run(engine: &mut Engine, prompt: &[i32], count: usize) -> Result<Self, Error> {
        let mut decoder = engine.decoder()?;
        let start = Instant::now();
        let mut next = decoder.prefill(prompt)?;
        let prompt_time = start.elapsed();
        let prompt_tokens = decoder.position()?;

        let mut tokens = vec![next];
        let start = Instant::now();
        let mut first_step = None;
        while tokens.len() < count {
            next = decoder.decode(next)?;
            tokens.push(next);
            first_step.get_or_insert_with(|| start.elapsed());
        }
        let decode_time = start.elapsed();
        let decoded = decoder.position()? - prompt_tokens;
        let steps = match first_step {
            Some(first) => DecodeSteps::Taken {
                first,
                rest: Speed::new(decoded - 1, decode_time - first),
            },
            None => DecodeSteps::None,
        };
        Ok(Generation {
            tokens,
            prompt: Speed::new(prompt_tokens, prompt_time),
            decode: Speed::new(decoded, decode_time),
            steps,
        })
    }

    /// The ids on stdout, the speed on stderr. Among several runs each line
    /// names its run, and the first decode step has a line of its own.
    fn report(&self, label: &Label) -> Result<(), Error> {
        let ids: Vec<String> = self.tokens.iter().map(i32::to_string).collect();
        let mut out = std::io::stdout();
        match label {
            Label::Single => writeln!(out, "{}", ids.join(","))?,
            Label::Numbered { .. } => writeln!(out, "{label}tokens: {}", ids.join(","))?,
        }
        let mut log = std::io::stderr();
        writeln!(log, "{label}prompt: {}", self.prompt)?;
        writeln!(log, "{label}decode: {}", self.decode)?;
        if let (Label::Numbered { .. }, DecodeSteps::Taken { first, rest }) = (label, &self.steps) {
            let seconds = first.as_secs_f64();
            writeln!(
                log,
                "{label}first decode step: {seconds:.4} s, rest: {rest}"
            )?;
        }
        Ok(())
    }
}

/// Tokens and the time they took.
struct Speed {
    tokens: i64,
    time: Duration,
}

impl Speed {
    fn new(tokens: i64, time: Duration) -> Self {
        Speed { tokens, time }
    }
}

impl std::fmt::Display for Speed {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let seconds = self.time.as_secs_f64();
        write!(formatter, "{} tokens in {seconds:.3} s", self.tokens)?;
        if self.tokens > 0 && seconds > 0.0 {
            write!(formatter, " ({:.1} tok/s)", self.tokens as f64 / seconds)?;
        }
        Ok(())
    }
}
