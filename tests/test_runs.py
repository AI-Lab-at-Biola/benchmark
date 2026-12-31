import tempfile
import unittest
from pathlib import Path

from dotenv import dotenv_values

from benchmark.benchmarks import math
from benchmark.runs import RunsError, load_runs, run_label

ROOT = Path(__file__).resolve().parents[1]

MATH_DEFAULTS = """
[benchmarks.math]
prompt_version = "v2"
order = 7
target = 81
previous_best = 71
wall_clock_min = 15
max_output_tokens = 400_000
max_tool_calls = 150
"""

# A fixed runs file for tests, so editing the real runs.toml never breaks them.
SAMPLE_RUNS = MATH_DEFAULTS + """
[[run]]
benchmark = "math"
provider = "openai"
model = "gpt-6.2-sol"
effort = "max"
"""


def example_env():
    env = dotenv_values(ROOT / ".env.example")
    env.update(OPENAI_API_KEY="test-key", ANTHROPIC_API_KEY="test-key")
    return env


def write_sample_runs(directory):
    """SAMPLE_RUNS written to directory/runs.toml; returns the path."""
    path = Path(directory) / "runs.toml"
    path.write_text(SAMPLE_RUNS)
    return path


def load_sample_runs():
    with tempfile.TemporaryDirectory() as root:
        return load_runs(write_sample_runs(root), example_env())


class LoadRunsTests(unittest.TestCase):
    def load(self, text, env=None, defaults=MATH_DEFAULTS):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "runs.toml"
            path.write_text(defaults + text)
            return load_runs(path, example_env() if env is None else env)

    def assertProblems(self, text, *fragments, env=None, defaults=MATH_DEFAULTS):
        with self.assertRaises(RunsError) as caught:
            self.load(text, env, defaults)
        for fragment in fragments:
            self.assertIn(fragment, str(caught.exception))

    def test_committed_runs_file_is_valid(self):
        # Only that it loads: its models and settings are meant to change.
        self.assertTrue(load_runs(ROOT / "runs.toml", example_env()))

    def test_sample_runs_file_loads(self):
        (config,) = load_sample_runs()
        self.assertEqual(config["benchmark"], "math")
        self.assertEqual(config["order"], 7)
        self.assertEqual(config["wall_clock_min"], 15.0)
        self.assertEqual(config["overrides"], {})

    def test_repeats_expand_and_settings_override_one_run(self):
        runs = self.load(
            """
            [[run]]
            benchmark = "math"
            provider = "anthropic"
            model = "claude-opus-5-5"
            effort = "max"
            repeats = 2
            [run.settings]
            wall_clock_min = 30
            order = 8

            [[run]]
            benchmark = "math"
            provider = "openai"
            model = "gpt-6.2-sol"
            effort = "high"
            """
        )
        self.assertEqual([c["repeat"] for c in runs], [1, 2, 1])
        self.assertEqual(runs[0]["wall_clock_min"], 30.0)
        self.assertIsInstance(runs[0]["wall_clock_min"], float)
        self.assertEqual(runs[0]["order"], 8)
        self.assertEqual(runs[0]["overrides"], {"wall_clock_min": 30, "order": 8})
        self.assertEqual(runs[2]["wall_clock_min"], 15.0)
        self.assertEqual(runs[2]["order"], 7)
        self.assertEqual(
            [run_label(c) for c in runs],
            [
                "claude-opus-5-5/max#1 (wall_clock_min=30, order=8)",
                "claude-opus-5-5/max#2 (wall_clock_min=30, order=8)",
                "gpt-6.2-sol/high",
            ],
        )

    def test_every_problem_is_reported_at_once(self):
        self.assertProblems(
            """
            [[run]]
            benchmark = "math"
            provider = "openai"
            model = "gpt-6.2-sol"
            effort = "max"
            repeats = 0
            colour = "blue"

            [[run]]
            benchmark = "theology"
            provider = "gemini"
            effort = "max"

            [[run]]
            benchmark = "math"
            provider = "openai"
            model = "gpt-6.2-sol"
            effort = "max"
            [run.settings]
            order = 7.5
            budget = 3
            """,
            "run 1: repeats must be a positive integer",
            "run 1: unknown keys colour",
            "run 2: missing model",
            "run 2: benchmark 'theology'",
            "run 2: provider 'gemini'",
            "run 3: settings.order: expected int",
            "run 3: unknown settings budget",
        )

    def test_missing_api_key_and_shared_setting(self):
        env = example_env()
        env["ANTHROPIC_API_KEY"] = ""
        self.assertProblems(
            """
            [[run]]
            benchmark = "math"
            provider = "anthropic"
            model = "claude-opus-5-5"
            effort = "max"

            [[run]]
            benchmark = "math"
            provider = "openai"
            model = "gpt-6.2-sol"
            effort = "max"
            """,
            "run 1: ANTHROPIC_API_KEY is missing",
            "run 2: target is not set in [benchmarks.math]",
            env=env,
            defaults=MATH_DEFAULTS.replace("target = 81\n", ""),
        )

    def test_unknown_benchmark_tables_and_settings(self):
        self.assertProblems(
            """
            budget = 3
            [benchmarks.theology]
            order = 7

            [[run]]
            benchmark = "math"
            provider = "openai"
            model = "gpt-6.2-sol"
            effort = "max"
            """,
            "[benchmarks.theology]: no benchmark named 'theology'",
            "[benchmarks.math]: unknown settings budget",
        )

    def test_env_holds_only_secrets(self):
        self.assertEqual(
            set(example_env()), {"ANTHROPIC_API_KEY", "OPENAI_API_KEY"}
        )

    def test_unknown_prompt_version(self):
        self.assertProblems(
            """
            [[run]]
            benchmark = "math"
            provider = "openai"
            model = "gpt-6.2-sol"
            effort = "max"
            [run.settings]
            prompt_version = "v99"
            """,
            "no prompt file math_v99.md",
        )

    def test_empty_and_malformed_files(self):
        self.assertProblems("", "no [[run]] entries")
        self.assertProblems("[[run]\n", "runs.toml")
        self.assertProblems(
            '[[run]]\nbenchmark = "math"', "benchmarks must be tables",
            defaults="benchmarks = 3\n",
        )


class MathPromptTests(unittest.TestCase):
    def test_every_prompt_version_renders(self):
        for path in sorted(math.PROMPT_DIR.glob("math_v*.md")):
            version = path.stem.removeprefix("math_")
            with self.subTest(version=version):
                runs = load_sample_runs()
                prompt = math.build_prompt({**runs[0], "prompt_version": version})
                self.assertIn("An order-7 stable marriage instance", prompt)
                self.assertIn("indexed 0..6", prompt)
                self.assertIn("about 15 minutes wall-clock", prompt)
                self.assertIn("400,000 output tokens", prompt)
                self.assertIn('"order": 7,', prompt)
                self.assertNotIn("{", prompt.replace('{\n  "order"', ""))


if __name__ == "__main__":
    unittest.main()
