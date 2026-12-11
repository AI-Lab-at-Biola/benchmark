# benchmark

This is the Biola AI LAB's independent LLM benchmark. Currently the benchmark gives Anthropic and OpenAI models a code sandbox and asks them to find stable marriage instances with as many stable matchings as possible, then verifies and logs the result.

## Setup

```bash
cp .env.example .env
```

Add your API keys to `.env`. That's all `.env` holds.

## Configure the runs

`runs.toml` holds everything else. `[benchmarks.math]` sets what every math run shares: prompt version, order, target, previous best, and the budget (wall clock, output tokens, tool calls). Each `[[run]]` sets `benchmark`, `provider`, `model`, `effort`, and optionally `repeats`. A `[run.settings]` table under a run overrides the shared settings for that run only. All runs start in parallel. See the comments in `runs.toml`.

## Run

```bash
uv run bench.py            # every run in runs.toml
uv run bench.py --check    # validate runs.toml and .env without calling any API
```

Results go to `out/<benchmark>/<model>/<datetime>_<model>/` as `run.json` and `run.md` (`_r<n>` is appended for repeats).

Tests: `uv run python -m unittest`

## Docker

```bash
mkdir -p out               # must exist before the first run so it isn't created as root
docker compose build
docker compose run --rm benchmark            # or: ... benchmark --check
```

The API keys in `.env` are passed in as environment variables. `runs.toml` and `out/` are mounted from the host, so editing `runs.toml` doesn't need a rebuild. Prompt or code changes do. Results are written as uid/gid 1000. Set `HOST_UID`/`HOST_GID` to match your user if it's different.

To run on a schedule, call the same command from cron:

```cron
0 3 * * * cd /path/to/benchmark && docker compose run --rm benchmark >> out/cron.log 2>&1
```

## Layout

- `bench.py` runs everything in `runs.toml` and writes the results.
- `runs.py` loads and validates `runs.toml`, and checks that `.env` has the API keys the runs need.
- `benchmarks/math.py` holds the math benchmark's settings, prompt, scoring, and report sections. Its prompt text is in `docs/math/math_<version>.md`.
- `model_calls.py` runs one model on Anthropic or OpenAI.
- `report.py` writes `run.md`.

## Roadmap

- Design Benchmark
- Theology Benchmark
