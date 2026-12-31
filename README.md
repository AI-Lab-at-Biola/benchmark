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
uv run bench            # every run in runs.toml
uv run bench --check    # validate runs.toml and .env without calling any API
```

Results go to `out/<benchmark>/<model>/<datetime>_<model>/` as `run.json` and `run.md` (`_r<n>` is appended for repeats).

If a run is cut off or its final answer is invalid, `result.valid` stays `false`. The latest valid profile found in the transcript, if any, is verified separately as `result.recovered_candidate`.

### Tool-call limit

`max_tool_calls` allows the same number of calls on both providers, but what happens after that differs:

- **OpenAI** enforces it in the API (also `max_tool_calls`). Its docs say extra calls are ignored, so the model can still write its final answer.
- **Anthropic** has no such setting for code execution, so the runner closes the stream when a call past the limit starts, and the run ends as cut off. That extra call may already have started on the server. The model can still answer after its last allowed call if it makes no further calls, unless the API pauses the turn (`pause_turn`) at the limit.

The two also count differently: Claude's file edits and shell commands are separate calls, while OpenAI counts each code interpreter call.

Tests: `uv run python -m unittest discover tests`

## Server

The server needs `git` and `uv`; `uv` installs the pinned Python and dependencies from `uv.lock`.

```bash
git clone <repo-url> benchmark && cd benchmark
git checkout <tag>                        # pin the code for the whole measurement window
uv sync --locked
cp .env.example .env && chmod 600 .env    # then add the API keys
mkdir -p out                              # cron.log goes here
uv run bench --check
```

Keep the code fixed while measuring: a change to the prompts or `model_calls.py` mid-window makes later runs incomparable with earlier ones. Update between windows only (`git fetch && git checkout <new-tag> && uv sync --locked`).

Runs take up to the wall-clock budget, so a schedule must not start one while another is still going. `flock -n` skips the new run instead:

```cron
0 3 * * * cd /path/to/benchmark && flock -n /tmp/benchmark.lock uv run bench >> out/cron.log 2>&1
```

Cron runs with a minimal `PATH`; if it can't find `uv`, use its full path (`which uv`).

To pull results back for analysis: `rsync -a <server>:/path/to/benchmark/out/ out/`

## Layout

Code is in `src/benchmark/`, tests in `tests/`. Prompts stay in `docs/`; `runs.toml`, `.env` and `out/` stay in the repo root.

- `bench.py` runs everything in `runs.toml` and writes the results (the `bench` command).
- `runs.py` loads and validates `runs.toml`, and checks that `.env` has the API keys the runs need.
- `benchmarks/math.py` holds the math benchmark's settings, prompt, scoring, and report sections. Its prompt text is in `docs/math/math_<version>.md`.
- `model_calls.py` runs one model on Anthropic or OpenAI.
- `report.py` writes `run.md`.

## Roadmap

- Design Benchmark
- Theology Benchmark
