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
    let prompt = args.prompt()?;
    let mut engine = Engine::open(
        args.model(),
        args.max_ctx(),
        args.max_chunk(),
        args.device(),
    )?;
    let generation = Generation::run(&mut engine, &prompt, args.n_predict())?;
    generation.report()
}

/// The tokens of one run and how long they took.
struct Generation {
    tokens: Vec<i32>,
    prompt: Speed,
    decode: Speed,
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
        while tokens.len() < count {
            next = decoder.decode(next)?;
            tokens.push(next);
        }
        let decode_time = start.elapsed();
        let decoded = decoder.position()? - prompt_tokens;
        Ok(Generation {
            tokens,
            prompt: Speed::new(prompt_tokens, prompt_time),
            decode: Speed::new(decoded, decode_time),
        })
    }

    /// The ids on stdout, the speed on stderr.
    fn report(&self) -> Result<(), Error> {
        let ids: Vec<String> = self.tokens.iter().map(i32::to_string).collect();
        writeln!(std::io::stdout(), "{}", ids.join(","))?;
        let mut log = std::io::stderr();
        writeln!(log, "prompt: {}", self.prompt)?;
        writeln!(log, "decode: {}", self.decode)?;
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
