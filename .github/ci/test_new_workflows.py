"""Which workflows check a pull request: they check new/, not server/."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from scratch_repo import write

WORKFLOWS = Path(__file__).resolve().parents[1] / "workflows"

# The jobs of ci.yml that a pull request to new/ starts.
NEW_BUILDS = ("build", "build-windows-hip")
# The jobs of ci.yml for server/ that a pull request starts, with the output of
# the planner that each reads.
OLD_BUILDS_ON_A_PULL_REQUEST = {"build-megakernel": "megakernel", "build-windows": "windows"}
# The jobs that existed before the checks of new/ replaced those of server/.
JOBS_BEFORE = {
    "arch-names.yml": {"arch-names"},
    "ci.yml": {
        "plan",
        "uv-workspace",
        "build",
        "build-new",
        "build-megakernel",
        "build-windows",
        "build-windows-hip",
    },
    "commit-style.yml": {"commit-style"},
    "env-flags.yml": {"env-flag-policy"},
    "function-length.yml": {"function-length"},
    "manual-frees.yml": {"manual-frees"},
    "model-isolation.yml": {"model-isolation"},
    "new-boundary.yml": {"new-boundary"},
}
# In new/ only the wrappers of graph/ggml/ may include ggml, check_new_boundary.py
# enforces it, and their deleters hold every release. build-new is now build.
REMOVED_JOBS = {
    ("manual-frees.yml", "manual-frees"),
    ("ci.yml", "build-new"),
}

# The script of each ratchet with the folders of new/ that start it.
RATCHETS = {
    "arch-names.yml": ("check_arch_names.py", ["new/luci/graph/**", "new/luci/testing/**"]),
    "model-isolation.yml": (
        "check_model_isolation.py",
        ["new/luci/**", "new/tests/**", "new/CMakeLists.txt"],
    ),
    "env-flags.yml": (
        "check_env_flags.py",
        ["new/luci/**", "new/app/src/**", "new/docs/environment.md"],
    ),
}

TIDY_VERSION = "23.1.6"
TIDY_SHA256 = "d1e5374190dec5976901dde4881eba7a11ce38f3c65b84c5364ac59f26ff042d"


def load(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def triggers(name: str) -> dict:
    # YAML 1.1 reads the key `on` as True.
    return load(name)[True]


def step(job: str, name: str) -> dict:
    return next(s for s in load("ci.yml")["jobs"][job]["steps"] if s.get("name") == name)


@pytest.mark.parametrize("name", RATCHETS)
def test_a_ratchet_checks_new(name: str) -> None:
    script, folders = RATCHETS[name]
    paths = triggers(name)["pull_request"]["paths"]
    assert paths[: len(folders)] == folders
    assert not any(path.startswith("server/") for path in paths)
    (job,) = load(name)["jobs"].values()
    assert f".github/ci/{script} --scope new " in job["steps"][-1]["run"]


@pytest.mark.parametrize("name", ["new-boundary.yml", "ci.yml", *RATCHETS])
def test_a_pull_request_to_main_starts_the_checks_of_new(name: str) -> None:
    pull_request = triggers(name)["pull_request"]
    # No branches means every branch.
    assert "main" in (pull_request or {}).get("branches", ["main"])


@pytest.mark.parametrize("job", NEW_BUILDS)
def test_a_build_of_new_is_not_left_to_a_hand(job: str) -> None:
    assert load("ci.yml")["jobs"][job]["if"] == (
        "${{ !cancelled() && needs.plan.outputs.new != 'false' }}"
    )


def test_the_build_keeps_the_name_of_the_required_check() -> None:
    assert load("ci.yml")["jobs"]["build"]["name"] == "Build (cmake + C++ CPU unit tests)"


@pytest.mark.parametrize(("job", "output"), OLD_BUILDS_ON_A_PULL_REQUEST.items())
def test_a_build_of_server_runs_on_a_pull_request(job: str, output: str) -> None:
    assert load("ci.yml")["jobs"][job]["if"] == (
        f"${{{{ !cancelled() && needs.plan.outputs.{output} != 'false' }}}}"
    )


def test_check_sh_is_not_run() -> None:
    jobs = load("ci.yml")["jobs"].values()
    assert not any("check.sh" in s.get("run", "") for job in jobs for s in job["steps"])
    assert "-E '^check_script$'" in step("build", "Run the unit tests of new/")["run"]


def test_no_job_is_missing() -> None:
    today = {
        (path.name, job) for path in WORKFLOWS.glob("*.yml") for job in load(path.name)["jobs"]
    }
    before = {(name, job) for name, jobs in JOBS_BEFORE.items() for job in jobs}
    assert before - today == REMOVED_JOBS


def test_clang_tidy_of_new_is_pinned_with_its_hash() -> None:
    install = step("build", "Install clang-tidy for new/")
    assert install["env"] == {"CLANG_TIDY_VERSION": TIDY_VERSION, "CLANG_TIDY_SHA256": TIDY_SHA256}
    requirement = '"clang-tidy==$CLANG_TIDY_VERSION --hash=sha256:$CLANG_TIDY_SHA256"'
    assert requirement in install["run"]
    assert "--require-hashes" in install["run"]


def run_step(
    name: str,
    root: Path,
    tools: dict[str, str],
    env: dict[str, str],
    job: str = "build",
) -> tuple[int, str]:
    """Run a step of a job of ci.yml in `root` as GitHub does, with `tools` first in PATH."""
    write(root, {f"bin/{tool}": f"#!/bin/sh\n{script}\n" for tool, script in tools.items()})
    for tool in tools:
        (root / "bin" / tool).chmod(0o755)
    path = f"{root / 'bin'}{os.pathsep}{os.environ['PATH']}"
    proc = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", step(job, name)["run"]],
        cwd=root,
        env={**os.environ, "PATH": path, "RUNNER_TEMP": str(root), **env},
        capture_output=True,
        text=True,
    )
    return proc.returncode, proc.stdout


@pytest.mark.parametrize(("found", "code"), [(TIDY_VERSION, 0), ("23.1.60", 1), ("18.1.3", 1)])
def test_another_clang_tidy_version_fails(tmp_path: Path, found: str, code: int) -> None:
    # The environment that the step would make, without a download.
    venv = "clang-tidy-venv/bin"
    write(
        tmp_path,
        {
            f"{venv}/pip": "#!/bin/sh\n",
            f"{venv}/clang-tidy": f"#!/bin/sh\necho '  LLVM version {found}'\n",
        },
    )
    (tmp_path / venv / "pip").chmod(0o755)
    (tmp_path / venv / "clang-tidy").chmod(0o755)
    env = {"CLANG_TIDY_VERSION": TIDY_VERSION, "CLANG_TIDY_SHA256": TIDY_SHA256}
    got, out = run_step("Install clang-tidy for new/", tmp_path, {"python3": ":"}, env)
    error = f"::error::clang-tidy is not version {TIDY_VERSION}\n"
    assert (got, out) == (code, f"  LLVM version {found}\n" + (error if code else ""))


@pytest.mark.parametrize(
    ("built", "host_code", "hip_code", "code"),
    [(("a", "b"), 0, 0, 0), (("a",), 0, 0, 1), (("a", "b"), 1, 0, 1), (("a", "b"), 0, 1, 1)],
    ids=["clean", "a-file-left-out", "a-warning", "a-warning-with-hip"],
)
def test_the_clang_tidy_step(
    tmp_path: Path, built: tuple[str, ...], host_code: int, hip_code: int, code: int
) -> None:
    units = [tmp_path / "new/luci" / f"{unit}.cpp" for unit in ("a", "b")]
    database = ", ".join(f'{{"file": "{tmp_path}/new/luci/{unit}.cpp"}}' for unit in built)
    # A probe and the folders that are not ours, none of them in the database.
    unchecked = ("luci/refused.probe", "deps/x", "app/x", "build/x", "build-hip/x")
    tool = "clang-tidy-venv/bin/run-clang-tidy.py"
    write(
        tmp_path,
        {
            **{f"new/{name}.cpp": "" for name in unchecked},
            "new/luci/a.cpp": "",
            "new/luci/b.cpp": "#ifdef LUCI_BACKEND_HIP\n",
            "new/build/compile_commands.json": f"[{database}]",
            tool: (
                f'#!/bin/sh\necho "$*" >> "{tmp_path}/calls"\n'
                f'case "$*" in *-DLUCI_BACKEND_HIP*) exit {hip_code} ;; esac\n'
                f"exit {host_code}\n"
            ),
        },
    )
    (tmp_path / tool).chmod(0o755)
    got, out = run_step("clang-tidy on new/", tmp_path, {}, {})
    if "b" not in built:
        error = f"::error::{units[1]} is not in compile_commands.json, "
        assert (got, out) == (code, error + "clang-tidy would leave it out\n")
        return
    summary = "clang-tidy checked 2 files, 1 of them also with LUCI_BACKEND_HIP\n"
    assert (got, out) == (code, summary)
    # Both runs happen, and the second one has only the unit that names HIP.
    _, hip_call = (tmp_path / "calls").read_text(encoding="utf-8").splitlines()
    assert hip_call.endswith(f"-extra-arg=-DLUCI_BACKEND_HIP {units[1]}$")


# The tests of the old engine, which only a start by hand runs.
OLD_TESTS = (
    "server/test/python",
    ".github/ci/test_check_encapsulation.py",
    ".github/ci/test_function_length.py",
    ".github/ci/test_sccache_launcher.py",
)


def collected_by_the_step(work: Path, event: str) -> set[str]:
    """The tests that the Python step of ci.yml would run on `event`."""
    # `uv run --frozen --no-sync` is left off and pytest only collects.
    pytest_here = f"{shlex.quote(sys.executable)} -m"
    collect = "--collect-only -p no:cacheprovider"
    repository = shlex.quote(str(Path(__file__).parents[2]))
    uv = {"uv": f'shift 3\ncd {repository} && exec {pytest_here} "$@" {collect}'}
    env = {"GITHUB_EVENT_NAME": event}
    name = "Python unit tests (no GPU/server/model required)"
    got, out = run_step(name, work, uv, env, job="uv-workspace")
    assert got == 0
    return {line for line in out.splitlines() if "::" in line}


@pytest.mark.parametrize("event", ["pull_request", "merge_group", "push"])
def test_the_old_tests_run_only_by_hand(tmp_path: Path, event: str) -> None:
    by_hand = collected_by_the_step(tmp_path / "by_hand", "workflow_dispatch")
    old = {test for test in by_hand if test.startswith(OLD_TESTS)}
    # Each of the old paths has tests that a start by hand runs.
    assert all(any(test.startswith(path) for test in old) for path in OLD_TESTS)
    got = collected_by_the_step(tmp_path / "event", event)
    assert got <= by_hand
    assert by_hand - got == old


BY_HAND = "github.event_name == 'workflow_dispatch' && "


def by_hand_only(job_name: str) -> tuple[str, str]:
    """The start of a job of new/ in ci.yml, right and left to a hand."""
    right = f"name: {job_name}\n    needs: [plan]\n    if: ${{{{ !cancelled() && "
    return right, right + BY_HAND


# (file, right text, wrong text, the test that has to see it). Each test gets an
# empty directory for what it writes.
WRONG_WORKFLOWS = {
    "the CUDA build only by hand": (
        "ci.yml",
        "needs.plan.outputs.windows",
        f"{BY_HAND}needs.plan.outputs.windows",
        lambda _: test_a_build_of_server_runs_on_a_pull_request("build-windows", "windows"),
    ),
    "the megakernel build only by hand": (
        "ci.yml",
        "needs.plan.outputs.megakernel",
        f"{BY_HAND}needs.plan.outputs.megakernel",
        lambda _: test_a_build_of_server_runs_on_a_pull_request("build-megakernel", "megakernel"),
    ),
    "build of new only by hand": (
        "ci.yml",
        *by_hand_only("Build (cmake + C++ CPU unit tests)"),
        lambda _: test_a_build_of_new_is_not_left_to_a_hand("build"),
    ),
    "HIP build of new only by hand": (
        "ci.yml",
        *by_hand_only("Build Windows (ROCm HIP, new/ library)"),
        lambda _: test_a_build_of_new_is_not_left_to_a_hand("build-windows-hip"),
    ),
    "another name of the required check": (
        "ci.yml",
        "name: Build (cmake + C++ CPU unit tests)",
        "name: Build new/",
        lambda _: test_the_build_keeps_the_name_of_the_required_check(),
    ),
    "the test of check.sh runs": (
        "ci.yml",
        " -E '^check_script$'",
        "",
        lambda _: test_check_sh_is_not_run(),
    ),
    "old tests on a pull request": (
        "ci.yml",
        ' "${old[@]}"',
        "",
        lambda work: test_the_old_tests_run_only_by_hand(work, "pull_request"),
    ),
    # pytest does not ignore a directory of testpaths that --ignore names.
    "old directory named to --ignore": (
        "ci.yml",
        "--ignore-glob='server/test/python/*'",
        "--ignore=server/test/python",
        lambda work: test_the_old_tests_run_only_by_hand(work, "pull_request"),
    ),
    "new checks on another branch": (
        "ci.yml",
        "branches: [main]",
        "branches: [release]",
        lambda _: test_a_pull_request_to_main_starts_the_checks_of_new("ci.yml"),
    ),
    "a path of server": (
        "arch-names.yml",
        "new/luci/graph/**",
        "server/src/common/**",
        lambda _: test_a_ratchet_checks_new("arch-names.yml"),
    ),
    "a check of server": (
        "arch-names.yml",
        "check_arch_names.py --scope new",
        "check_arch_names.py",
        lambda _: test_a_ratchet_checks_new("arch-names.yml"),
    ),
    "a missing job": (
        "function-length.yml",
        "  function-length:\n",
        "  function-lengths:\n",
        lambda _: test_no_job_is_missing(),
    ),
    "no hash is required": (
        "ci.yml",
        "--require-hashes ",
        "",
        lambda _: test_clang_tidy_of_new_is_pinned_with_its_hash(),
    ),
    "no version is pinned": (
        "ci.yml",
        "clang-tidy==$CLANG_TIDY_VERSION",
        "clang-tidy",
        lambda _: test_clang_tidy_of_new_is_pinned_with_its_hash(),
    ),
    "another version passes": (
        "ci.yml",
        'is not version $CLANG_TIDY_VERSION"\n            exit 1',
        'is not version $CLANG_TIDY_VERSION"\n            exit 0',
        lambda work: test_another_clang_tidy_version_fails(work, "18.1.3", 1),
    ),
    "a file left out passes": (
        "ci.yml",
        '[ "$left_out" -eq 0 ] || exit 1',
        ":",
        lambda work: test_the_clang_tidy_step(work, ("a",), 0, 0, 1),
    ),
    "the program is checked": (
        "ci.yml",
        '-path "$PWD/app" -o ',
        "",
        lambda work: test_the_clang_tidy_step(work, ("a", "b"), 0, 0, 0),
    ),
    "a warning passes": (
        "ci.yml",
        "\\.cpp$' || status=1",
        "\\.cpp$' || true",
        lambda work: test_the_clang_tidy_step(work, ("a", "b"), 1, 0, 1),
    ),
    "a warning with HIP passes": (
        "ci.yml",
        '"${hip[@]/%/\\$}" || status=1',
        '"${hip[@]/%/\\$}" || true',
        lambda work: test_the_clang_tidy_step(work, ("a", "b"), 0, 1, 1),
    ),
}


@pytest.mark.parametrize("wrong_workflow", WRONG_WORKFLOWS)
def test_a_wrong_workflow_is_caught(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wrong_workflow: str
) -> None:
    name, right, wrong, check = WRONG_WORKFLOWS[wrong_workflow]
    copies = tmp_path / "workflows"
    write(copies, {p.name: p.read_text(encoding="utf-8") for p in WORKFLOWS.glob("*.yml")})
    text = (copies / name).read_text(encoding="utf-8")
    assert right in text
    write(copies, {name: text.replace(right, wrong, 1)})
    monkeypatch.setattr(sys.modules[__name__], "WORKFLOWS", copies)
    with pytest.raises(AssertionError):
        check(tmp_path / "work")
