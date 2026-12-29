//! --repeat and several --tokens-file.

use super::*;

/// A complete line without --repeat and without a prompt.
const LINE: [&str; 10] = [
    "--model",
    "m.gguf",
    "--n-predict",
    "4",
    "--max-ctx",
    "2048",
    "--max-chunk",
    "512",
    "--device",
    "gpu",
];

fn parse(options: &[&str]) -> Result<Args, Error> {
    Args::parse(LINE.iter().chain(options).map(OsString::from))
}

#[test]
fn a_prompt_runs_once_without_repeat() {
    let args = parse(&["--tokens", "1,2,3"]).unwrap();
    assert_eq!(args.repeat(), 1);
    assert!(args.further_prompts().unwrap().is_empty());
}

#[test]
fn reads_several_files_and_a_repeat() {
    let args = parse(&["--tokens-file", "a", "--repeat", "3", "--tokens-file", "b"]).unwrap();
    assert_eq!(args.repeat(), 3);
    assert_eq!(args.prompt, Prompt::File(PathBuf::from("a")));
    assert_eq!(args.further_files, [PathBuf::from("b")]);
}

#[test]
fn refuses_a_bad_repeat() {
    let error = parse(&["--tokens", "1", "--repeat", "0"]).unwrap_err();
    assert_eq!(error.to_string(), "--repeat is a number above 0, not '0'");
}
