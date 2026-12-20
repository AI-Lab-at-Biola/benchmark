"""Run every [[run]] in runs.toml, all in parallel.

    uv run bench                        # runs.toml in the repo root
    uv run bench --runs other.toml
    uv run bench --check                # validate runs.toml and .env, call no API

API keys come from .env (or the environment); everything else comes from runs.toml.
Each run writes out/<benchmark>/<model>/<datetime>_<model>[_r<n>]/run.json and run.md.
"""

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
import traceback
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from benchmark import report
from benchmark.benchmarks import BENCHMARKS
from benchmark.model_calls import (
    CODE_EXECUTION_TOOL,
    OPENAI_CODE_TOOL,
    current_run_label,
    run_model_async,
    run_openai_async,
)
from benchmark.runs import RunsError, load_runs, run_label

ROOT = Path(__file__).resolve().parents[2]  # the repo: runs.toml, .env, out/
OUTPUT_DIR = ROOT / "out"


def run_dir(started, config):
    """out/<benchmark>/<model>/<datetime>_<model>[_r<n>]/, created new; never an existing folder.

    Two runs that would share a name (same model, same second) get _2, _3, ... appended.
    """
    model = re.sub(r"[^A-Za-z0-9._-]", "_", config["model"]).strip(".") or "model"
    name = f"{started:%Y-%m-%d_%H%M%S}_{model}"
    if config["repeats"] > 1:
        name += f"_r{config['repeat']}"
    parent = OUTPUT_DIR / config["benchmark"] / model
    parent.mkdir(parents=True, exist_ok=True)
    path, duplicate = parent / name, 1
    while True:
        try:
            path.mkdir()
            return path
        except FileExistsError:
            duplicate += 1
            path = parent / f"{name}_{duplicate}"


def write_results(config, prompt, run, out, started):
    """Score a finished run and write run.json and run.md. Returns the result."""
    benchmark = BENCHMARKS[config["benchmark"]]
    result = benchmark.score(config, run)
    version = benchmark.prompt_version(config)
    is_openai = config["provider"] == "openai"
    record = {
        "started_at": started.isoformat(timespec="seconds"),
        "prompt_version": version,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "code_execution_tool": OPENAI_CODE_TOOL if is_openai else CODE_EXECUTION_TOOL,
        "config": config,
        "result": result,
        "run": run,
    }
    (out / "run.json").write_text(json.dumps(record, indent=2, default=str))
    title = (
        f"{config['benchmark'].capitalize()} track: {config['model']}"
        f" · {started:%Y-%m-%d %H:%M}"
    )
    summary = benchmark.summary_rows(config, run, result)
    summary += report.run_summary_rows(config, run, version)
    sections = benchmark.answer_markdown(result)
    report.write_markdown(out / "run.md", title, summary, sections, prompt, run)
    return result


async def execute(config, out, started):
    """One run, start to finish. Returns (succeeded, summary line) and never raises,
    so one run crashing leaves the others going."""
    current_run_label.set(run_label(config))
    benchmark = BENCHMARKS[config["benchmark"]]
    try:
        prompt = benchmark.build_prompt(config)
        call = run_openai_async if config["provider"] == "openai" else run_model_async
        run = await call(config, prompt)
        # Scoring is CPU-bound; a thread keeps the other runs' streams flowing meanwhile.
        result = await asyncio.to_thread(
            write_results, config, prompt, run, out, started
        )
        return True, benchmark.console_line(config, result)
    except Exception:
        (out / "error.txt").write_text(traceback.format_exc())
        traceback.print_exc()
        return False, "crashed; traceback in error.txt"


async def execute_all(configs, out_dirs, started):
    return await asyncio.gather(
        *(execute(c, out, started) for c, out in zip(configs, out_dirs))
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the benchmarks in runs.toml.")
    parser.add_argument(
        "--runs", type=Path, default=ROOT / "runs.toml", help="runs file to use"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="validate the runs file and .env, list the runs, and exit",
    )
    args = parser.parse_args(argv)

    load_dotenv(ROOT / ".env")
    try:
        configs = load_runs(args.runs, os.environ)
    except RunsError as error:
        sys.exit(str(error))

    print(f"{len(configs)} run(s):")
    for config in configs:
        overrides = config["overrides"]
        note = f" · overrides {overrides}" if overrides else ""
        print(f"  {config['benchmark']} · {config['provider']} · {run_label(config)}{note}")
    if args.check:
        return

    started = datetime.now().astimezone()
    out_dirs = [run_dir(started, config) for config in configs]
    outcomes = asyncio.run(execute_all(configs, out_dirs, started))

    print("\nResults:")
    for config, out, (_, line) in zip(configs, out_dirs, outcomes):
        print(f"[{run_label(config)}] {line} · {out}")
    if not all(succeeded for succeeded, _ in outcomes):
        sys.exit(1)


if __name__ == "__main__":
    main()
