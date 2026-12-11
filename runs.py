"""runs.toml: which models run, on which benchmark, and how many times.

Each [[run]] names benchmark, provider, model and effort, plus optional repeats (default 1)
and a [run.settings] table that overrides that benchmark's .env settings for this run only.
load_runs expands repeats and returns one config dict per run, the shape model_calls expects.
"""

import tomllib

from benchmarks import BENCHMARKS
from model_calls import API_KEY_VARS

RUN_KEYS = {"benchmark", "provider", "model", "effort", "repeats", "settings"}
REQUIRED_RUN_KEYS = ("benchmark", "provider", "model", "effort")


class RunsError(Exception):
    """runs.toml or .env can't produce a valid set of runs; the message lists every problem."""


def parse_setting(kind, value, from_env):
    """Convert one setting to its type. .env values are strings; TOML values are already typed."""
    if from_env:
        return kind(value.strip())
    if kind is float and isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, kind) and not isinstance(value, bool):
        return value
    raise ValueError(f"expected {kind.__name__}, got {value!r}")


def resolve_settings(benchmark, env, overrides):
    """The benchmark's settings from .env with overrides applied, and any problems."""
    settings, problems = {}, []
    for name, (env_var, kind) in benchmark.SETTINGS.items():
        if name in overrides:
            raw, from_env, source = overrides[name], False, f"settings.{name}"
        elif env.get(env_var, "").strip():
            raw, from_env, source = env[env_var], True, env_var
        else:
            problems.append(f"{env_var} is missing from .env")
            continue
        try:
            settings[name] = parse_setting(kind, raw, from_env)
        except ValueError as error:
            problems.append(f"{source}: {error}")
    unknown = sorted(set(overrides) - set(benchmark.SETTINGS))
    if unknown:
        known = ", ".join(benchmark.SETTINGS)
        problems.append(f"unknown settings {', '.join(unknown)} (known: {known})")
    if not problems:
        problems += benchmark.check_settings(settings)
    return settings, problems


def run_problems(entry, env):
    """Problems with one [[run]] entry's own fields (not its settings)."""
    problems = [f"missing {key}" for key in REQUIRED_RUN_KEYS if not entry.get(key)]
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
    extra = sorted(set(document) - {"run"})
    problems = [f"unknown top-level keys {', '.join(extra)}"] if extra else []

    runs = []
    for number, entry in enumerate(entries, start=1):
        entry_problems = run_problems(entry, env)
        if not entry_problems:
            overrides = entry.get("settings", {})
            benchmark = BENCHMARKS[entry["benchmark"]]
            settings, entry_problems = resolve_settings(benchmark, env, overrides)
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
    """How progress lines name a run: model/effort, plus #n when it repeats."""
    label = f"{config['model']}/{config['effort']}"
    if config["repeats"] > 1:
        label += f"#{config['repeat']}"
    return label
