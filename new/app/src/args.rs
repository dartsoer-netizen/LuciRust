//! The command line.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use crate::error::Error;
use crate::ffi::Device;

pub const USAGE: &str = "usage: luci --model PATH (--tokens ID,ID,... | --tokens-file PATH...) \
--n-predict N --max-ctx N --max-chunk N --device cpu|gpu [--repeat N]";

/// How often each prompt runs without --repeat.
const DEFAULT_REPEAT: i32 = 1;

/// Where the first prompt comes from.
#[derive(Debug, PartialEq, Eq)]
pub enum Prompt {
    List(Vec<i32>),
    File(PathBuf),
}

/// What the user asked for.
#[derive(Debug, PartialEq, Eq)]
pub struct Args {
    model: PathBuf,
    prompt: Prompt,
    /// The files of the prompts that run after the first, in this order.
    further_files: Vec<PathBuf>,
    repeat: usize,
    n_predict: usize,
    max_ctx: i32,
    max_chunk: i32,
    device: Device,
}

/// The names of the devices.
struct DeviceNames;

impl DeviceNames {
    const TABLE: [(&str, Device); 2] = [("cpu", Device::Cpu), ("gpu", Device::Gpu)];

    fn parse(name: &str) -> Result<Device, Error> {
        Self::TABLE
            .iter()
            .find(|(known, _)| *known == name)
            .map(|(_, device)| *device)
            .ok_or_else(|| Error::new(format!("--device is cpu or gpu, not '{name}'")))
    }
}

/// The options as given, each at most once but --tokens-file.
#[derive(Default)]
struct Given {
    model: Option<OsString>,
    tokens: Option<OsString>,
    tokens_files: Vec<OsString>,
    repeat: Option<OsString>,
    n_predict: Option<OsString>,
    max_ctx: Option<OsString>,
    max_chunk: Option<OsString>,
    device: Option<OsString>,
}

impl Given {
    fn read(arguments: impl IntoIterator<Item = OsString>) -> Result<Self, Error> {
        let mut given = Given::default();
        let mut arguments = arguments.into_iter();
        while let Some(option) = arguments.next() {
            let name = option.to_string_lossy();
            if name == "--tokens-file" {
                given.tokens_files.push(value(&name, arguments.next())?);
                continue;
            }
            let slot = match name.as_ref() {
                "--model" => &mut given.model,
                "--tokens" => &mut given.tokens,
                "--repeat" => &mut given.repeat,
                "--n-predict" => &mut given.n_predict,
                "--max-ctx" => &mut given.max_ctx,
                "--max-chunk" => &mut given.max_chunk,
                "--device" => &mut given.device,
                _ => return Err(Error::new(format!("unknown argument '{name}'"))),
            };
            if slot.replace(value(&name, arguments.next())?).is_some() {
                return Err(Error::new(format!("{name} is given twice")));
            }
        }
        Ok(given)
    }
}

impl Args {
    /// Reads the arguments after the name of the program.
    pub fn parse(arguments: impl IntoIterator<Item = OsString>) -> Result<Self, Error> {
        let given = Given::read(arguments)?;
        let mut files = given.tokens_files.into_iter().map(PathBuf::from);
        let prompt = match (given.tokens, files.next()) {
            (Some(list), None) => Prompt::List(token_ids(&text("--tokens", list)?)?),
            (None, Some(file)) => Prompt::File(file),
            _ => return Err(Error::new("give one of --tokens and --tokens-file")),
        };
        let further_files = files.collect();
        let repeat = match given.repeat {
            Some(value) => positive("--repeat", Some(value))?,
            None => DEFAULT_REPEAT,
        };
        let n_predict = positive("--n-predict", given.n_predict)?;
        Ok(Args {
            model: PathBuf::from(required("--model", given.model)?),
            prompt,
            further_files,
            repeat: count("--repeat", repeat)?,
            n_predict: count("--n-predict", n_predict)?,
            max_ctx: positive("--max-ctx", given.max_ctx)?,
            max_chunk: positive("--max-chunk", given.max_chunk)?,
            device: DeviceNames::parse(&text("--device", required("--device", given.device)?)?)?,
        })
    }

    pub fn model(&self) -> &PathBuf {
        &self.model
    }

    /// The tokens of the first prompt, read from its file if they are in one.
    pub fn prompt(&self) -> Result<Vec<i32>, Error> {
        match &self.prompt {
            Prompt::List(ids) => Ok(ids.clone()),
            Prompt::File(path) => file_ids(path),
        }
    }

    /// The tokens of each prompt after the first.
    pub fn further_prompts(&self) -> Result<Vec<Vec<i32>>, Error> {
        self.further_files
            .iter()
            .map(|path| file_ids(path))
            .collect()
    }

    pub fn repeat(&self) -> usize {
        self.repeat
    }

    pub fn n_predict(&self) -> usize {
        self.n_predict
    }

    pub fn max_ctx(&self) -> i32 {
        self.max_ctx
    }

    pub fn max_chunk(&self) -> i32 {
        self.max_chunk
    }

    pub fn device(&self) -> Device {
        self.device
    }
}

/// The argument after the option `name`.
fn value(name: &str, value: Option<OsString>) -> Result<OsString, Error> {
    value.ok_or_else(|| Error::new(format!("{name} needs a value")))
}

fn file_ids(path: &Path) -> Result<Vec<i32>, Error> {
    let content = std::fs::read_to_string(path)
        .map_err(|error| Error::new(format!("cannot read {}: {error}", path.display())))?;
    token_ids(&content)
}

fn count(name: &str, number: i32) -> Result<usize, Error> {
    usize::try_from(number).map_err(|_| Error::new(format!("{name} is too large")))
}

fn required(name: &str, value: Option<OsString>) -> Result<OsString, Error> {
    value.ok_or_else(|| Error::new(format!("{name} is missing")))
}

fn text(name: &str, value: OsString) -> Result<String, Error> {
    value
        .into_string()
        .map_err(|_| Error::new(format!("{name} is not valid text")))
}

fn positive(name: &str, value: Option<OsString>) -> Result<i32, Error> {
    let value = text(name, required(name, value)?)?;
    value
        .parse()
        .ok()
        .filter(|number| *number > 0)
        .ok_or_else(|| Error::new(format!("{name} is a number above 0, not '{value}'")))
}

/// Ids separated by commas or white space.
fn token_ids(list: &str) -> Result<Vec<i32>, Error> {
    let ids = list
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|word| !word.is_empty())
        .map(|word| {
            word.parse()
                .map_err(|_| Error::new(format!("'{word}' is not a token id")))
        })
        .collect::<Result<Vec<i32>, Error>>()?;
    if ids.is_empty() {
        return Err(Error::new("the prompt has no tokens"));
    }
    Ok(ids)
}

#[cfg(test)]
#[path = "tests/args.rs"]
mod tests;

#[cfg(test)]
#[path = "tests/args_repeat.rs"]
mod repeat_tests;
