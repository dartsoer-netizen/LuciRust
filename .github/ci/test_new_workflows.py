"""Which workflows check a pull request: those of new/, not those of server/."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from scratch_repo import commit, git, write

WORKFLOWS = Path(__file__).resolve().parents[1] / "workflows"

# The checks of server/ with a workflow of their own.
OLD_CHECKS = ("arch-names.yml", "model-isolation.yml", "function-length.yml", "env-flags.yml")
# The jobs of ci.yml for server/, with the output of the planner that each reads.
OLD_BUILDS = {
    "build": "cpp",
    "build-megakernel": "megakernel",
    "build-windows": "windows",
    "build-windows-hip": "windows",
}
# The jobs that existed before the checks of new/ replaced those of server/.
JOBS_BEFORE = {
    "arch-names.yml": {"arch-names"},
    "ci.yml": {"plan", "uv-workspace", "build", "build-new", *OLD_BUILDS},
    "commit-style.yml": {"commit-style"},
    "env-flags.yml": {"env-flag-policy"},
    "function-length.yml": {"function-length"},
    "manual-frees.yml": {"manual-frees"},
    "model-isolation.yml": {"model-isolation"},
    "new-boundary.yml": {"new-boundary"},
}
# The only job that was removed. In new/ only the wrappers of graph/ggml/ may
# include ggml, check_new_boundary.py enforces it, and their deleters hold every
# release.
REMOVED_JOBS = {("manual-frees.yml", "manual-frees")}

NEW_CHECKS = {
    "arch-names": ("Architecture names ratchet (new/)", "check_arch_names.py"),
    "model-isolation": ("Model isolation ratchet (new/)", "check_model_isolation.py"),
    "env-flag-policy": ("Env flag policy (new/)", "check_env_flags.py"),
}

ON_PULL_REQUEST_OR_BY_HAND = (
    "${{ github.event_name == 'pull_request' || github.event_name == 'workflow_dispatch' }}"
)

TIDY_VERSION = "23.1.6"
TIDY_SHA256 = "d1e5374190dec5976901dde4881eba7a11ce38f3c65b84c5364ac59f26ff042d"


def load(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def triggers(name: str) -> dict:
    # YAML 1.1 reads the key `on` as True.
    return load(name)[True]


def step(job: str, name: str) -> dict:
    return next(s for s in load("ci.yml")["jobs"][job]["steps"] if s.get("name") == name)


@pytest.mark.parametrize("name", OLD_CHECKS)
def test_an_old_check_starts_only_by_hand(name: str) -> None:
    assert list(triggers(name)) == ["workflow_dispatch"]
    assert triggers(name)["workflow_dispatch"]["inputs"]["base"]["default"] == "origin/main"
    # By hand there is no pull request to take a commit from.
    assert "github.event.pull_request" not in (WORKFLOWS / name).read_text(encoding="utf-8")


@pytest.mark.parametrize(("job", "output"), OLD_BUILDS.items())
def test_an_old_build_runs_only_by_hand(job: str, output: str) -> None:
    assert load("ci.yml")["jobs"][job]["if"] == (
        "${{ !cancelled() && github.event_name == 'workflow_dispatch' "
        f"&& needs.plan.outputs.{output} != 'false' }}}}"
    )


@pytest.mark.parametrize("name", ["new-checks.yml", "new-boundary.yml", "ci.yml"])
def test_a_pull_request_to_main_starts_the_checks_of_new(name: str) -> None:
    pull_request = triggers(name)["pull_request"]
    # No branches means every branch.
    assert "main" in (pull_request or {}).get("branches", ["main"])


def test_the_build_of_new_is_not_left_to_a_hand() -> None:
    assert load("ci.yml")["jobs"]["build-new"]["if"] == (
        "${{ !cancelled() && needs.plan.outputs.new != 'false' }}"
    )


def test_the_checks_of_new_have_no_path_filter() -> None:
    assert triggers("new-checks.yml")["pull_request"] == {"branches": ["main"]}
    assert "workflow_dispatch" in triggers("new-checks.yml")


def test_new_checks_runs_each_check_for_new() -> None:
    jobs = load("new-checks.yml")["jobs"]
    assert set(jobs) == set(NEW_CHECKS)
    for job, (name, script) in NEW_CHECKS.items():
        assert jobs[job]["name"] == name
        assert "if" not in jobs[job]
        assert f".github/ci/{script} --scope new " in jobs[job]["steps"][-1]["run"]


def test_no_job_is_missing() -> None:
    today = {
        (path.name, job) for path in WORKFLOWS.glob("*.yml") for job in load(path.name)["jobs"]
    }
    before = {(name, job) for name, jobs in JOBS_BEFORE.items() for job in jobs}
    assert before - today == REMOVED_JOBS


def test_clang_tidy_of_new_is_pinned_with_its_hash() -> None:
    install = step("build-new", "Install clang-tidy for new/")
    assert install["env"] == {"CLANG_TIDY_VERSION": TIDY_VERSION, "CLANG_TIDY_SHA256": TIDY_SHA256}
    requirement = '"clang-tidy==$CLANG_TIDY_VERSION --hash=sha256:$CLANG_TIDY_SHA256"'
    assert requirement in install["run"]
    assert "--require-hashes" in install["run"]


def test_the_server_checks_of_build_have_their_base_by_hand() -> None:
    assert triggers("ci.yml")["workflow_dispatch"]["inputs"]["base"]["default"] == "origin/main"
    fetch = step("build", "Fetch the pull request base")
    encapsulation = step("build", "Encapsulation ratchet")
    tidy = step("build", "clang-tidy on changed lines")
    assert fetch["if"] == tidy["if"] == ON_PULL_REQUEST_OR_BY_HAND
    assert "if" not in encapsulation
    assert fetch["env"] == {"BASE": "${{ github.event.pull_request.base.sha || inputs.base }}"}
    assert encapsulation["env"] == tidy["env"] == {"BASE": "${{ steps.base.outputs.sha }}"}
    assert fetch["id"] == "base"


@pytest.mark.parametrize("base", ["origin/main", "main", "full id"])
def test_the_base_of_build_is_resolved_in_a_shallow_checkout(tmp_path: Path, base: str) -> None:
    origin = tmp_path / "origin"
    origin.mkdir(parents=True)
    main_commit = commit(origin, {"a": "main"})
    git(origin, "branch", "-M", "main")
    git(origin, "checkout", "-q", "-b", "feature")
    commit(origin, {"a": "feature"})
    git(tmp_path, "clone", "-q", "--depth=1", "--branch=feature", origin.as_uri(), "checkout")
    output = tmp_path / "output"
    env = {"BASE": main_commit if base == "full id" else base, "GITHUB_OUTPUT": str(output)}
    got, _ = run_step("Fetch the pull request base", tmp_path / "checkout", {}, env, job="build")
    assert got == 0
    assert output.read_text(encoding="utf-8") == f"sha={main_commit}\n"


def run_step(
    name: str,
    root: Path,
    tools: dict[str, str],
    env: dict[str, str],
    job: str = "build-new",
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
    ("built", "tidy_code", "code"),
    [(("a", "b"), 0, 0), (("a",), 0, 1), (("a", "b"), 1, 1)],
    ids=["clean", "a-file-left-out", "a-warning"],
)
def test_the_clang_tidy_step(
    tmp_path: Path, built: tuple[str, ...], tidy_code: int, code: int
) -> None:
    units = [tmp_path / "new/luci" / f"{unit}.cpp" for unit in ("a", "b")]
    database = ", ".join(f'{{"file": "{tmp_path}/new/luci/{unit}.cpp"}}' for unit in built)
    write(tmp_path, {str(unit): "" for unit in units})
    write(
        tmp_path,
        {
            "new/luci/refused.probe.cpp": "",
            "new/tests/.keep": "",
            "new/build/compile_commands.json": f"[{database}]",
            "clang-tidy-venv/bin/run-clang-tidy.py": f"#!/bin/sh\nexit {tidy_code}\n",
        },
    )
    (tmp_path / "clang-tidy-venv/bin/run-clang-tidy.py").chmod(0o755)
    got, out = run_step("clang-tidy on new/", tmp_path, {}, {})
    left_out = (
        f"::error::{units[1]} is not in compile_commands.json, clang-tidy would leave it out\n"
    )
    expected = {"clean": "clang-tidy checked 2 files\n", "left out": left_out, "warning": ""}
    case = "left out" if "b" not in built else "warning" if tidy_code else "clean"
    assert (got, out) == (code, expected[case])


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


def fetch_or_tidy_step(base: str) -> tuple[str, str]:
    """The start of a conditional step of build, right and with the old condition."""
    right = f"if: {ON_PULL_REQUEST_OR_BY_HAND}\n        env:\n          BASE: {base}"
    old = "${{ github.event_name == 'pull_request' }}"
    return right, right.replace(ON_PULL_REQUEST_OR_BY_HAND, old)


def old_build_if(name_line: str) -> tuple[str, str]:
    """The text of one old job in ci.yml, right and without its condition."""
    right = f"{name_line}\n    needs: [plan]\n    if: ${{{{ !cancelled() && {BY_HAND}"
    return right, right.replace(BY_HAND, "")


# (file, right text, wrong text, the test that has to see it). Each test gets an
# empty directory for what it writes.
WRONG_WORKFLOWS = {
    "old check on a pull request": (
        "arch-names.yml",
        "on:\n",
        "on:\n  pull_request:\n",
        lambda _: test_an_old_check_starts_only_by_hand("arch-names.yml"),
    ),
    **{
        f"old job {job} on a pull request": (
            "ci.yml",
            *old_build_if(name_line),
            lambda _, job=job: test_an_old_build_runs_only_by_hand(job, OLD_BUILDS[job]),
        )
        for job, name_line in {
            "build-windows": "    name: Build Windows (MSVC + CUDA, library + server targets)",
            "build-windows-hip": "    name: Build Windows (ROCm HIP, server targets)",
        }.items()
    },
    # The only jobs that read their output of the planner.
    **{
        f"old job {job} on a pull request": (
            "ci.yml",
            f"{BY_HAND}needs.plan.outputs.{OLD_BUILDS[job]}",
            f"needs.plan.outputs.{OLD_BUILDS[job]}",
            lambda _, job=job: test_an_old_build_runs_only_by_hand(job, OLD_BUILDS[job]),
        )
        for job in ("build", "build-megakernel")
    },
    "base of server not fetched by hand": (
        "ci.yml",
        *fetch_or_tidy_step("${{ github.event.pull_request.base.sha || inputs.base }}"),
        lambda _: test_the_server_checks_of_build_have_their_base_by_hand(),
    ),
    "clang-tidy of server skipped by hand": (
        "ci.yml",
        *fetch_or_tidy_step("${{ steps.base.outputs.sha }}"),
        lambda _: test_the_server_checks_of_build_have_their_base_by_hand(),
    ),
    "encapsulation of server without a base by hand": (
        "ci.yml",
        "BASE: ${{ steps.base.outputs.sha }}\n        run: |\n          python3 -m venv",
        "BASE: ${{ github.event.pull_request.base.sha }}\n        run: |\n          python3 -m venv",
        lambda _: test_the_server_checks_of_build_have_their_base_by_hand(),
    ),
    "origin/ is sent to the remote": (
        "ci.yml",
        '"${BASE#origin/}"',
        '"$BASE"',
        lambda work: test_the_base_of_build_is_resolved_in_a_shallow_checkout(work, "origin/main"),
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
        "new-checks.yml",
        "branches: [main]",
        "branches: [release]",
        lambda _: test_a_pull_request_to_main_starts_the_checks_of_new("new-checks.yml"),
    ),
    "build of new only by hand": (
        "ci.yml",
        "if: ${{ !cancelled() && needs.plan.outputs.new",
        f"if: ${{{{ !cancelled() && {BY_HAND}needs.plan.outputs.new",
        lambda _: test_the_build_of_new_is_not_left_to_a_hand(),
    ),
    "a path filter": (
        "new-checks.yml",
        "branches: [main]\n",
        "branches: [main]\n    paths: ['new/**']\n",
        lambda _: test_the_checks_of_new_have_no_path_filter(),
    ),
    "a check of server": (
        "new-checks.yml",
        "check_arch_names.py --scope new",
        "check_arch_names.py",
        lambda _: test_new_checks_runs_each_check_for_new(),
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
        lambda work: test_the_clang_tidy_step(work, ("a",), 0, 1),
    ),
    "a warning passes": (
        "ci.yml",
        "\\.cpp$'\n",
        "\\.cpp$' || true\n",
        lambda work: test_the_clang_tidy_step(work, ("a", "b"), 1, 1),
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
