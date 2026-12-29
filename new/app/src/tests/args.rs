use super::*;

const COMPLETE: [&str; 12] = [
    "--model",
    "m.gguf",
    "--tokens",
    "1,2,3",
    "--n-predict",
    "4",
    "--max-ctx",
    "2048",
    "--max-chunk",
    "512",
    "--device",
    "gpu",
];

fn parse(arguments: &[&str]) -> Result<Args, Error> {
    Args::parse(arguments.iter().map(OsString::from))
}

fn refused(arguments: &[&str]) -> String {
    parse(arguments).unwrap_err().to_string()
}

/// COMPLETE with `value` for `option`.
fn with(option: &str, value: &'static str) -> Vec<&'static str> {
    let mut arguments = COMPLETE.to_vec();
    let at = arguments.iter().position(|a| *a == option).unwrap();
    arguments[at + 1] = value;
    arguments
}

/// COMPLETE without `option` and its value.
fn without(option: &str) -> Vec<&'static str> {
    let mut arguments = COMPLETE.to_vec();
    let at = arguments.iter().position(|a| *a == option).unwrap();
    arguments.drain(at..at + 2);
    arguments
}

#[test]
fn reads_a_complete_line() {
    let args = parse(&COMPLETE).unwrap();
    assert_eq!(args.model(), &PathBuf::from("m.gguf"));
    assert_eq!(args.prompt().unwrap(), [1, 2, 3]);
    assert_eq!(args.n_predict(), 4);
    assert_eq!((args.max_ctx(), args.max_chunk()), (2048, 512));
    assert_eq!(args.device(), Device::Gpu);
}

#[test]
fn every_option_is_required() {
    for option in [
        "--model",
        "--n-predict",
        "--max-ctx",
        "--max-chunk",
        "--device",
    ] {
        assert!(refused(&without(option)).contains(option), "{option}");
    }
    assert!(refused(&without("--tokens")).contains("one of"));
}

#[test]
fn refuses_bad_values() {
    assert!(refused(&with("--n-predict", "0")).contains("--n-predict"));
    assert!(refused(&with("--max-ctx", "-1")).contains("--max-ctx"));
    assert!(refused(&with("--max-chunk", "3000000000")).contains("--max-chunk"));
    assert!(refused(&with("--device", "tpu")).contains("tpu"));
    assert!(refused(&with("--tokens", "1,x")).contains("'x'"));
    assert!(refused(&with("--tokens", " , ")).contains("no tokens"));
}

#[test]
fn refuses_bad_options() {
    assert!(refused(&["--colour", "red"]).contains("--colour"));
    assert!(refused(&["--model"]).contains("needs a value"));
    assert!(refused(&["--model", "a", "--model", "b"]).contains("twice"));
    let mut both = COMPLETE.to_vec();
    both.extend(["--tokens-file", "t"]);
    assert!(refused(&both).contains("one of"));
}

#[test]
fn a_file_is_read_when_the_prompt_is_asked_for() {
    let mut arguments = without("--tokens");
    arguments.extend(["--tokens-file", "/no/such/file"]);
    let error = parse(&arguments).unwrap().prompt().unwrap_err();
    assert!(error.to_string().contains("/no/such/file"));
}

#[test]
fn ids_are_separated_by_commas_or_space() {
    assert_eq!(token_ids("5, 6\n7,\n").unwrap(), [5, 6, 7]);
}
