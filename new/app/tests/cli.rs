//! Runs the program. The tests that need files read them from LUCI_TEST_DIR,
//! which CTest sets (see app/CMakeLists.txt): they are ignored without it.

use std::path::PathBuf;
use std::process::{Command, Output};

fn luci(arguments: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_luci"))
        .args(arguments)
        .output()
        .unwrap()
}

fn file(name: &str) -> String {
    let directory = std::env::var_os("LUCI_TEST_DIR").expect("LUCI_TEST_DIR: run through ctest");
    PathBuf::from(directory)
        .join(name)
        .into_os_string()
        .into_string()
        .unwrap()
}

/// A run with the settings of luci_synthetic_reference.
fn run(model: &str, prompt: [&str; 2], device: &str) -> Output {
    let [option, value] = prompt;
    luci(&[
        "--model",
        model,
        option,
        value,
        "--n-predict",
        "7",
        "--max-ctx",
        "2048",
        "--max-chunk",
        "512",
        "--device",
        device,
    ])
}

fn fails_with(output: &Output, text: &str) {
    let log = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "{log}");
    assert!(output.stdout.is_empty());
    assert!(log.contains(text), "{log}");
}

#[test]
fn bad_arguments_are_refused() {
    fails_with(&luci(&[]), "usage: luci");
    fails_with(&luci(&["--colour", "red"]), "unknown argument");
}

#[test]
fn a_missing_model_is_reported() {
    let output = run("/no/such/model.gguf", ["--tokens", "1"], "cpu");
    fails_with(&output, "/no/such/model.gguf");
}

#[test]
#[ignore = "needs the synthetic model: run through ctest"]
fn a_token_outside_the_vocabulary_is_reported() {
    let output = run(&file("model.gguf"), ["--tokens", "1,1024"], "cpu");
    fails_with(&output, "1024");
}

#[test]
#[ignore = "needs the synthetic model: run through ctest"]
fn computing_on_the_cpu_is_refused() {
    let output = run(&file("model.gguf"), ["--tokens", "1,2,3"], "cpu");
    fails_with(&output, "only as GPU kernels");
    assert_eq!(output.status.code(), Some(1));
}

#[test]
#[ignore = "needs a GPU and the synthetic model: run through ctest in a hip build"]
fn gpu_generates_the_tokens_of_the_decoder() {
    let output = run(
        &file("model.gguf"),
        ["--tokens-file", &file("prompt.txt")],
        "gpu",
    );
    let log = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{log}");
    let expected = std::fs::read_to_string(file("expected.txt")).unwrap();
    assert_eq!(String::from_utf8_lossy(&output.stdout), expected);
    assert!(log.contains("prompt: 1100 tokens"), "{log}");
    assert!(log.contains("decode: 6 tokens"), "{log}");
}
