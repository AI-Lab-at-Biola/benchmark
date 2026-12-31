import asyncio
import contextlib
import io
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from benchmark import bench
from benchmark import model_calls
from benchmark.benchmarks import math
from test_runs import example_env, load_sample_runs, write_sample_runs

STARTED = datetime(2026, 11, 17, 12, 30, 45).astimezone()

# Order 3 with men and women's preferences opposed: 3 stable matchings.
MEN = [[1, 2, 3], [3, 1, 2], [2, 3, 1]]
WOMEN = [[3, 2, 1], [1, 3, 2], [2, 1, 3]]


def fake_run(answer):
    text = f"Done.\n```json\n{json.dumps(answer)}\n```"
    return {
        "served_model": "served",
        "usage": {
            "input": 1,
            "output": 2,
            "cache_read": 0,
            "cache_write": 0,
            "thinking": 0,
        },
        "tool_calls": 0,
        "wall_clock_min": 0.1,
        "stop": {"reason": "completed", "budget_exhausted": None, "error": None},
        "responses": [
            {"stop_reason": "completed", "blocks": [{"type": "text", "text": text}]}
        ],
    }


class RunDirTests(unittest.TestCase):
    def test_layout_repeats_and_collisions(self):
        config = {"benchmark": "math", "model": "gpt-6.2-sol", "repeat": 1, "repeats": 1}
        with tempfile.TemporaryDirectory() as root, patch.object(
            bench, "OUTPUT_DIR", Path(root)
        ):
            base = Path(root) / "math" / "gpt-6.2-sol"
            first = bench.run_dir(STARTED, config)
            self.assertEqual(first, base / "2026-11-17_123045_gpt-6.2-sol")
            # Same model, same second (e.g. two efforts): a new folder, never the old one.
            self.assertEqual(
                bench.run_dir(STARTED, config), base / "2026-11-17_123045_gpt-6.2-sol_2"
            )
            repeat = {**config, "repeat": 2, "repeats": 3}
            self.assertEqual(
                bench.run_dir(STARTED, repeat), base / "2026-11-17_123045_gpt-6.2-sol_r2"
            )
            escaped = bench.run_dir(STARTED, {**config, "model": "../provider/model"})
            self.assertTrue(escaped.resolve().is_relative_to(Path(root).resolve()))
            self.assertEqual(escaped.parent.name, "_provider_model")


class ParallelRunTests(unittest.TestCase):
    def test_runs_in_parallel_and_one_crash_spares_the_rest(self):
        configs = load_sample_runs()
        configs = [
            {**configs[0], "order": 3, "target": 2},
            {**configs[0], "model": "other-model", "order": 3, "target": 2},
        ]
        both_started = asyncio.Event()
        seen = []

        async def fake_openai(config, prompt):
            seen.append(model_calls.current_run_label.get())
            if len(seen) == len(configs):
                both_started.set()
            # Neither run finishes until both have started: proves they run concurrently.
            await asyncio.wait_for(both_started.wait(), timeout=2)
            if config["model"] == "other-model":
                raise RuntimeError("boom")
            answer = {
                "order": 3,
                "men": MEN,
                "women": WOMEN,
                "claimed_stable_matchings": 3,
                "strategy_summary": "test",
            }
            return fake_run(answer)

        with tempfile.TemporaryDirectory() as root, patch.object(
            bench, "OUTPUT_DIR", Path(root)
        ), patch.object(bench, "run_openai_async", fake_openai), contextlib.redirect_stderr(
            io.StringIO()
        ):
            outs = [bench.run_dir(STARTED, c) for c in configs]
            outcomes = asyncio.run(bench.execute_all(configs, outs, STARTED))

            self.assertEqual(sorted(seen), ["gpt-6.2-sol/max", "other-model/max"])
            (ok, line), (crash_ok, crash_line) = outcomes
            self.assertTrue(ok)
            self.assertIn("verified Φ: 3", line)
            self.assertIn("Escalate", line)  # 3 > target 2
            record = json.loads((outs[0] / "run.json").read_text())
            self.assertEqual(record["result"]["verified_phi"], 3)
            self.assertEqual(record["prompt_version"], "math-v2")
            self.assertIn("| Verified Φ | 3 |", (outs[0] / "run.md").read_text())

            self.assertFalse(crash_ok)
            self.assertIn("error.txt", crash_line)
            self.assertIn("RuntimeError: boom", (outs[1] / "error.txt").read_text())

    def test_raw_run_survives_scoring_crash(self):
        config = {**load_sample_runs()[0], "order": 3}
        run = fake_run([])
        with tempfile.TemporaryDirectory() as root:
            with patch.object(math, "score", side_effect=RuntimeError("boom")):
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    bench.write_results(config, "prompt", run, Path(root), STARTED)
            record = json.loads((Path(root) / "run.json").read_text())
        self.assertEqual(record["run"], run)
        self.assertEqual(record["config"], config)
        self.assertIsNone(record["result"])

    def test_cut_off_run_reports_recovered_candidate(self):
        config = {**load_sample_runs()[0], "order": 3, "target": 2}
        run = fake_run(
            {"order": 3, "men": MEN, "women": WOMEN, "claimed_stable_matchings": 3}
        )
        run["stop"]["reason"] = "cut off"
        with tempfile.TemporaryDirectory() as root:
            result = bench.write_results(config, "prompt", run, Path(root), STARTED)
            record = json.loads((Path(root) / "run.json").read_text())
            markdown = (Path(root) / "run.md").read_text()
        self.assertEqual(record["result"], result)
        self.assertFalse(result["valid"])
        self.assertIn("| Verified Φ | INVALID: run did not finish", markdown)
        self.assertIn("| Recovered candidate | verified Φ 3", markdown)
        line = math.console_line(config, result)
        self.assertIn("recovered candidate: verified Φ 3", line)
        self.assertIn("Escalate", line)  # 3 > target 2

    def test_status_lines_carry_the_run_label(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            model_calls.status(0, "plain")
            token = model_calls.current_run_label.set("m/max")
            model_calls.status(0, "labelled")
            model_calls.current_run_label.reset(token)
        plain, labelled = out.getvalue().splitlines()
        self.assertNotIn("[m/max]", plain)
        self.assertIn("[m/max] labelled", labelled)


class ColoredLabelTests(unittest.TestCase):
    CONFIG = {"model": "m", "effort": "max", "repeat": 1, "repeats": 1, "overrides": {}}

    def label(self, index, tty=True, env=None):
        with patch.object(bench.sys.stdout, "isatty", return_value=tty), patch.dict(
            "os.environ", env or {}, clear=True
        ):
            return bench.colored_label(self.CONFIG, index)

    def test_each_run_gets_its_own_color_in_a_terminal(self):
        first, second = self.label(0), self.label(1)
        self.assertIn("m/max", first)
        self.assertNotEqual(first, second)
        self.assertTrue(first.startswith("\033[") and first.endswith("\033[0m"))

    def test_plain_when_piped_or_no_color(self):
        self.assertEqual(self.label(0, tty=False), "m/max")
        self.assertEqual(self.label(0, env={"NO_COLOR": "1"}), "m/max")


class CheckTests(unittest.TestCase):
    def test_check_lists_runs_without_calling_apis(self):
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as root, patch.dict(
            "os.environ", example_env(), clear=True
        ), patch("benchmark.bench.load_dotenv"), patch.object(
            bench, "execute_all"
        ) as execute_all, contextlib.redirect_stdout(out):
            bench.main(["--check", "--runs", str(write_sample_runs(root))])
        execute_all.assert_not_called()
        self.assertIn("math · openai · gpt-6.2-sol/max", out.getvalue())


if __name__ == "__main__":
    unittest.main()
