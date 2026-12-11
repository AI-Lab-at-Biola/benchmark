"""Benchmarks by the name runs.toml gives them in its `benchmark` field.

Each benchmark module provides:
  SETTINGS                      setting name -> (.env variable, type); includes the run budget
                                (wall_clock_min, max_tool_calls, max_output_tokens)
  check_settings(settings)      problems with resolved settings, empty when fine
  prompt_version(settings)      label recorded with every run, e.g. "math-v2"
  build_prompt(settings)        the prompt text
  score(config, run)            the result dict for a finished run
  summary_rows(config, run, result), answer_markdown(result), console_line(config, result)
                                its parts of run.md and the console summary
"""

from benchmarks import math

BENCHMARKS = {"math": math}
