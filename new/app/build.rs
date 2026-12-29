//! Links the program to libluci of a CMake build of new/.

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

const VARIABLE: &str = "LUCI_BUILD_DIR";

fn main() -> ExitCode {
    println!("cargo::rerun-if-env-changed={VARIABLE}");
    match library_folder() {
        Ok(folder) => {
            println!("cargo::rustc-link-search=native={folder}");
            println!("cargo::rustc-link-lib=dylib=luci");
            // The program finds libluci in the build tree.
            println!("cargo::rustc-link-arg=-Wl,-rpath,{folder}");
            ExitCode::SUCCESS
        }
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}

/// The folder of libluci.so, as an absolute path.
fn library_folder() -> Result<String, String> {
    let build = env::var_os(VARIABLE).ok_or_else(|| {
        format!(
            "{VARIABLE} is not set: set it to the CMake build folder of new/, \
             for example {VARIABLE}=$PWD/new/build"
        )
    })?;
    // A relative folder is read from where cargo runs the script, app/.
    let library = PathBuf::from(&build).join("luci/c_api/libluci.so");
    let library = library.canonicalize().map_err(|error| {
        format!(
            "{VARIABLE}: cannot find {}: {error}. Build the CMake folder first.",
            library.display()
        )
    })?;
    println!("cargo::rerun-if-changed={}", library.display());
    library
        .parent()
        .and_then(|folder| folder.to_str())
        .map(str::to_owned)
        .ok_or_else(|| format!("{VARIABLE}: the path is not valid UTF-8"))
}
