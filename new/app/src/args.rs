//! The command line.

use std::ffi::OsString;
use std::path::PathBuf;

use crate::error::Error;
use crate::ffi::Device;

pub const USAGE: &str = "usage: luci --model PATH (--tokens ID,ID,... | --tokens-file PATH) \
--n-predict N --max-ctx N --max-chunk N --device cpu|gpu";

/// Where the prompt comes from.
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

/// The options as given, each at most once.
#[derive(Default)]
struct Given {
    model: Option<OsString>,
    tokens: Option<OsString>,
    tokens_file: Option<OsString>,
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
            let slot = match name.as_ref() {
                "--model" => &mut given.model,
                "--tokens" => &mut given.tokens,
                "--tokens-file" => &mut given.tokens_file,
                "--n-predict" => &mut given.n_predict,
                "--max-ctx" => &mut given.max_ctx,
                "--max-chunk" => &mut given.max_chunk,
                "--device" => &mut given.device,
                _ => return Err(Error::new(format!("unknown argument '{name}'"))),
            };
            let value = arguments
                .next()
                .ok_or_else(|| Error::new(format!("{name} needs a value")))?;
            if slot.replace(value).is_some() {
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
        let prompt = match (given.tokens, given.tokens_file) {
            (Some(list), None) => Prompt::List(token_ids(&text("--tokens", list)?)?),
            (None, Some(path)) => Prompt::File(PathBuf::from(path)),
            _ => return Err(Error::new("give one of --tokens and --tokens-file")),
        };
        let n_predict = positive("--n-predict", given.n_predict)?;
        Ok(Args {
            model: PathBuf::from(required("--model", given.model)?),
            prompt,
            n_predict: usize::try_from(n_predict)
                .map_err(|_| Error::new("--n-predict is too large"))?,
            max_ctx: positive("--max-ctx", given.max_ctx)?,
            max_chunk: positive("--max-chunk", given.max_chunk)?,
            device: DeviceNames::parse(&text("--device", required("--device", given.device)?)?)?,
        })
    }

    pub fn model(&self) -> &PathBuf {
        &self.model
    }

    /// The tokens of the prompt, read from the file if they are in one.
    pub fn prompt(&self) -> Result<Vec<i32>, Error> {
        match &self.prompt {
            Prompt::List(ids) => Ok(ids.clone()),
            Prompt::File(path) => {
                let content = std::fs::read_to_string(path).map_err(|error| {
                    Error::new(format!("cannot read {}: {error}", path.display()))
                })?;
                token_ids(&content)
            }
        }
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
