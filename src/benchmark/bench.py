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
# ANSI colors for run labels, given out in runs.toml order: cyan, magenta, yellow, green,
# blue, then the bright variants.
RUN_COLORS = ("36", "35", "33", "32", "34", "96", "95", "93", "92", "94")


def colored_label(config, index):
    """run_label in the index-th run color, or plain when stdout isn't a terminal
    (cron logs, pipes) or NO_COLOR is set."""
    label = run_label(config)
    if os.environ.get("NO_COLOR") or not sys.stdout.isatty():
        return label
    return f"\033[{RUN_COLORS[index % len(RUN_COLORS)]}m{label}\033[0m"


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
    """Save a finished run, score it, and write run.json and run.md. Returns the result."""
    benchmark = BENCHMARKS[config["benchmark"]]
    version = benchmark.prompt_version(config)
    is_openai = config["provider"] == "openai"
    record = {
        "started_at": started.isoformat(timespec="seconds"),
        "prompt_version": version,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "code_execution_tool": OPENAI_CODE_TOOL if is_openai else CODE_EXECUTION_TOOL,
        "config": config,
        "result": None,
        "run": run,
    }
    # Saved before scoring, so a scoring crash can't lose the run.
    (out / "run.json").write_text(json.dumps(record, indent=2, default=str))
    result = benchmark.score(config, run)
    record["result"] = result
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


async def execute(config, out, started, label):
    """One run, start to finish. Returns (succeeded, summary line) and never raises,
    so one run crashing leaves the others going. label names it in progress lines."""
    current_run_label.set(label)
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
        *(
            execute(c, out, started, colored_label(c, i))
            for i, (c, out) in enumerate(zip(configs, out_dirs))
        )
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
    for i, config in enumerate(configs):
        overrides = config["overrides"]
        note = f" · overrides {overrides}" if overrides else ""
        label = colored_label(config, i)
        print(f"  {config['benchmark']} · {config['provider']} · {label}{note}")
    if args.check:
        return

    started = datetime.now().astimezone()
    out_dirs = [run_dir(started, config) for config in configs]
    outcomes = asyncio.run(execute_all(configs, out_dirs, started))

    print("\nResults:")
    for i, (config, out, (_, line)) in enumerate(zip(configs, out_dirs, outcomes)):
        print(f"[{colored_label(config, i)}] {line} · {out}")
    if not all(succeeded for succeeded, _ in outcomes):
        sys.exit(1)


if __name__ == "__main__":
    main()
