# benchmark

This is the Biola AI LAB's independent LLM benchmark. Currently the benchmark gives an Anthropic or OpenAI model a code sandbox and asks it to find stable marriage instances with as many stable matchings as possible, then verifies and logs the result.

## Setup

Create a `.env` in the repo root:

```bash
cp .env.example .env
```

Add your API keys in the `.env` file.

## Run

```
uv run math_bench.py
```

Set `MATH_MODEL` to `gpt-6.2-sol` or `gpt-6.2-astra` with `MATH_PROVIDER=openai`. Both use the existing Responses API runner.

Results go to `out/math/<model>/<datetime>_<model>/` as `run.json` and `run.md`.

If a run is cut off or its final answer is invalid, `result.valid` stays `false`. The latest valid profile found in the transcript, if any, is verified separately as `result.recovered_candidate`.

### Tool-call limit

`MATH_MAX_TOOL_CALLS` allows the same number of calls on both providers, but what happens after that differs:

- **OpenAI** enforces it in the API (`max_tool_calls`). Its docs say extra calls are ignored, so the model can still write its final answer.
- **Anthropic** has no such setting for code execution, so the runner closes the stream when a call past the limit starts, and the run ends as cut off. That extra call may already have started on the server. The model can still answer after its last allowed call if it makes no further calls, unless the API pauses the turn (`pause_turn`) at the limit.

The two also count differently: Claude's file edits and shell commands are separate calls, while OpenAI counts each code interpreter call.

Tests: `uv run python -m unittest`

## Roadmap

- Design Benchmark
- Theology Benchmark
