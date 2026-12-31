"""runs.toml: benchmark settings, and which models run on which benchmark, how many times.

[benchmarks.<name>] holds the settings every run of that benchmark shares. Each [[run]] names
benchmark, provider, model and effort, plus optional repeats (default 1) and a [run.settings]
table that overrides the benchmark's settings for this run only. .env holds only API keys.
load_runs expands repeats and returns one config dict per run, the shape model_calls expects.
"""

import tomllib

from benchmark.benchmarks import BENCHMARKS
from benchmark.model_calls import API_KEY_VARS

RUN_KEYS = {"benchmark", "provider", "model", "effort", "repeats", "settings"}
REQUIRED_RUN_KEYS = ("benchmark", "provider", "model", "effort")


class RunsError(Exception):
    """runs.toml or .env can't produce a valid set of runs; the message lists every problem."""


def parse_setting(kind, value):
    """Check one TOML value against its setting's type; ints are accepted for floats."""
    if kind is float and isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, kind) and not isinstance(value, bool):
        return value
    raise ValueError(f"expected {kind.__name__}, got {value!r}")


def unknown_settings(benchmark, names):
    unknown = sorted(set(names) - set(benchmark.SETTINGS))
    if not unknown:
        return []
    known = ", ".join(benchmark.SETTINGS)
    return [f"unknown settings {', '.join(unknown)} (known: {known})"]


def resolve_settings(benchmark, defaults, overrides):
    """The benchmark's [benchmarks.<name>] settings with a run's overrides applied,
    and any problems with the result."""
    settings, problems = {}, []
    for name, kind in benchmark.SETTINGS.items():
        if name in overrides:
            raw, source = overrides[name], f"settings.{name}"
        elif name in defaults:
            raw, source = defaults[name], name
        else:
            problems.append(f"{name} is not set in [benchmarks.{benchmark.NAME}]")
            continue
        try:
            settings[name] = parse_setting(kind, raw)
        except ValueError as error:
            problems.append(f"{source}: {error}")
    problems += unknown_settings(benchmark, overrides)
    if not problems:
        problems += benchmark.check_settings(settings)
    return settings, problems


def run_problems(entry, env):
    """Problems with one [[run]] entry's own fields (not its settings)."""
    if not isinstance(entry, dict):
        return ["must be a [[run]] table"]
    problems = [f"missing {key}" for key in REQUIRED_RUN_KEYS if not entry.get(key)]
    not_strings = [
        f"{key} must be a string, got {entry[key]!r}"
        for key in REQUIRED_RUN_KEYS
        if entry.get(key) and not isinstance(entry[key], str)
    ]
    if not_strings:
        return problems + not_strings
    unknown = sorted(set(entry) - RUN_KEYS)
    if unknown:
        problems.append(f"unknown keys {', '.join(unknown)}")
    if entry.get("benchmark") and entry["benchmark"] not in BENCHMARKS:
        problems.append(
            f"benchmark {entry['benchmark']!r} is not one of {', '.join(BENCHMARKS)}"
        )
    provider = entry.get("provider")
    if provider and provider not in API_KEY_VARS:
        problems.append(f"provider {provider!r} is not one of {', '.join(API_KEY_VARS)}")
    elif provider and not env.get(API_KEY_VARS[provider], "").strip():
        problems.append(f"{API_KEY_VARS[provider]} is missing from .env")
    repeats = entry.get("repeats", 1)
    if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats < 1:
        problems.append(f"repeats must be a positive integer, got {repeats!r}")
    if not isinstance(entry.get("settings", {}), dict):
        problems.append("settings must be a table")
    return problems


def load_runs(path, env):
    """Every run in runs.toml, repeats expanded, in file order. Raises RunsError."""
    try:
        with open(path, "rb") as file:
            document = tomllib.load(file)
    except FileNotFoundError:
        raise RunsError(f"{path} not found") from None
    except tomllib.TOMLDecodeError as error:
        raise RunsError(f"{path}: {error}") from None

    entries = document.get("run")
    if not isinstance(entries, list) or not entries:
        raise RunsError(f"{path} has no [[run]] entries")
    extra = sorted(set(document) - {"run", "benchmarks"})
    problems = [f"unknown top-level keys {', '.join(extra)}"] if extra else []
    defaults = document.get("benchmarks", {})
    if not isinstance(defaults, dict) or not all(
        isinstance(table, dict) for table in defaults.values()
    ):
        raise RunsError(f"{path}: benchmarks must be tables like [benchmarks.math]")
    for name in sorted(set(defaults) - set(BENCHMARKS)):
        problems.append(f"[benchmarks.{name}]: no benchmark named {name!r}")
    for name, table in defaults.items():
        if name in BENCHMARKS:
            problems += [
                f"[benchmarks.{name}]: {p}"
                for p in unknown_settings(BENCHMARKS[name], table)
            ]

    runs = []
    for number, entry in enumerate(entries, start=1):
        entry_problems = run_problems(entry, env)
        fields = entry if isinstance(entry, dict) else {}
        name, overrides = fields.get("benchmark"), fields.get("settings", {})
        if isinstance(name, str) and name in BENCHMARKS and isinstance(overrides, dict):
            settings, setting_problems = resolve_settings(
                BENCHMARKS[name], defaults.get(name, {}), overrides
            )
            entry_problems += setting_problems
        if entry_problems:
            problems += [f"run {number}: {p}" for p in entry_problems]
            continue
        repeats = entry.get("repeats", 1)
        for repeat in range(1, repeats + 1):
            runs.append(
                {
                    "benchmark": entry["benchmark"],
                    "provider": entry["provider"],
                    "model": entry["model"],
                    "effort": entry["effort"],
                    "repeat": repeat,
                    "repeats": repeats,
                    **settings,
                    "overrides": dict(overrides),
                }
            )
    if problems:
        raise RunsError(f"{path}:\n" + "\n".join(f"  - {p}" for p in problems))
    return runs


def run_label(config):
    """How progress lines name a run: model/effort, #n when it repeats, then its overrides."""
    label = f"{config['model']}/{config['effort']}"
    if config["repeats"] > 1:
        label += f"#{config['repeat']}"
    if config["overrides"]:
        overrides = ", ".join(f"{k}={v}" for k, v in config["overrides"].items())
        label += f" ({overrides})"
    return label
