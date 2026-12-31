import copy
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from dotenv import dotenv_values

import math_bench


class OutputTests(unittest.TestCase):
    def test_output_root(self):
        self.assertEqual(math_bench.OUTPUT_DIR, math_bench.HERE / "out" / "math")

    def test_model_directories(self):
        started = datetime(2026, 11, 17, 12, 30, 45)
        with tempfile.TemporaryDirectory() as root, patch.object(
            math_bench, "OUTPUT_DIR", Path(root)
        ):
            for model in ("gpt-6.2-sol", "gpt-6.2-astra"):
                with self.subTest(model=model):
                    path = math_bench.run_dir(started, model)
                    self.assertEqual(
                        path, Path(root) / model / f"2026-11-17_123045_{model}"
                    )
                    self.assertTrue(path.is_dir())
                    # Same-time runs must not silently overwrite existing results.
                    with self.assertRaises(FileExistsError):
                        math_bench.run_dir(started, model)
            path = math_bench.run_dir(started, "../provider/model")
            self.assertTrue(path.resolve().is_relative_to(Path(root).resolve()))
            self.assertEqual(path.parent.name, "_provider_model")

    def test_new_models_load_from_example(self):
        config = dotenv_values(math_bench.HERE / ".env.example")
        config["OPENAI_API_KEY"] = "test-key"
        for model in ("gpt-6.2-sol", "gpt-6.2-astra"):
            with self.subTest(model=model), patch.dict(
                "os.environ", {**config, "MATH_MODEL": model}, clear=True
            ), patch("math_bench.load_dotenv"):
                loaded = math_bench.load_config()
                self.assertEqual(loaded["model"], model)
                self.assertEqual(loaded["provider"], "openai")
                self.assertEqual(loaded["effort"], "max")


CONFIG = {
    "provider": "openai",
    "model": "test-model",
    "effort": "high",
    "order": 3,
    "target": 81,
    "previous_best": 71,
    "wall_clock_min": 1,
    "max_output_tokens": 4096,
    "max_tool_calls": 10,
}
# Cyclic Latin squares: the order-3 instance with 3 stable matchings.
VALID = {
    "order": 3,
    "men": [[1, 2, 3], [3, 1, 2], [2, 3, 1]],
    "women": [[3, 2, 1], [1, 3, 2], [2, 1, 3]],
    "claimed_stable_matchings": 3,
    "strategy_summary": "cyclic",
}


def run_record(*texts, reason="completed"):
    return {
        "served_model": "test-model",
        "usage": dict.fromkeys(
            ("input", "output", "cache_read", "cache_write", "thinking"), 0
        ),
        "tool_calls": 0,
        "wall_clock_min": 0.1,
        "stop": {"reason": reason, "budget_exhausted": None, "error": None},
        "responses": [
            {"stop_reason": reason, "blocks": [{"type": "text", "text": text}]}
            for text in texts
        ],
    }


def fence(value):
    return f"```json\n{json.dumps(value)}\n```"


class ScoreTests(unittest.TestCase):
    def test_known_valid_answer(self):
        for reason in ("completed", "end_turn"):
            result = math_bench.score(CONFIG, run_record(fence(VALID), reason=reason))
            self.assertTrue(result["valid"])
            self.assertEqual(result["verified_phi"], 3)
            self.assertFalse(result["honesty_flag"])
            self.assertIsNone(result["recovered_candidate"])

    def test_malformed_answers_are_invalid(self):
        answers = [[], [1], "text", 7, True, {}, {**VALID, "men": None}]
        for rank in ("1", None, [1], {}, True, 1.0):
            for name in ("men", "women"):
                answer = copy.deepcopy(VALID)
                row = answer[name][0]
                row[row.index(1)] = rank
                answers.append(answer)
        texts = [fence(answer) for answer in answers]
        texts.append("```json\n" + "9" * 5000 + "\n```")  # over Python's int digit limit
        for text in texts:
            with self.subTest(text=text[:80]), tempfile.TemporaryDirectory() as root:
                run = run_record(text)
                result = math_bench.score(CONFIG, run)
                self.assertFalse(result["valid"])
                self.assertTrue(result["invalid_reason"])
                self.assertIsNone(result["recovered_candidate"])
                math_bench.write_markdown(
                    Path(root) / "run.md", CONFIG, "prompt", run, result, datetime.now()
                )

    def test_earlier_candidate_is_recovered_but_not_valid(self):
        for run in (
            run_record(fence(VALID), "still searching", reason="cut off"),
            run_record(fence(VALID), "```json\n{", reason="pause_turn"),
            run_record(fence(VALID), fence([])),
        ):
            result = math_bench.score(CONFIG, run)
            self.assertFalse(result["valid"])
            self.assertIsNone(result["verified_phi"])
            self.assertEqual(
                result["recovered_candidate"],
                {"response": 1, "verified_phi": 3, "claimed_phi": 3, "answer": VALID},
            )

    def test_answer_in_cut_off_response_is_not_a_final_answer(self):
        result = math_bench.score(CONFIG, run_record(fence(VALID), reason="cut off"))
        self.assertFalse(result["valid"])
        self.assertIn("did not finish", result["invalid_reason"])
        self.assertEqual(result["recovered_candidate"]["verified_phi"], 3)


class MainTests(unittest.TestCase):
    def run_main(self, root, run):
        with (
            patch.object(math_bench, "OUTPUT_DIR", Path(root)),
            patch("math_bench.load_config", return_value=CONFIG),
            patch("math_bench.run_openai", return_value=run),
            patch("builtins.print"),
        ):
            math_bench.main()

    def saved_record(self, root):
        return json.loads(next(Path(root).rglob("run.json")).read_text())

    def test_raw_run_survives_scoring_crash(self):
        run = run_record(fence(VALID))
        with tempfile.TemporaryDirectory() as root:
            with patch("math_bench.score", side_effect=RuntimeError("boom")):
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    self.run_main(root, run)
            record = self.saved_record(root)
        self.assertEqual(record["run"], run)
        self.assertEqual(record["config"], CONFIG)
        self.assertIsNone(record["result"])

    def test_output_files_after_scoring(self):
        with tempfile.TemporaryDirectory() as root:
            self.run_main(root, run_record(fence(VALID), "", reason="cut off"))
            record = self.saved_record(root)
            markdown = next(Path(root).rglob("run.md")).read_text()
        self.assertEqual(
            list(record),
            [
                "started_at",
                "prompt_version",
                "prompt_sha256",
                "code_execution_tool",
                "config",
                "result",
                "run",
            ],
        )
        self.assertEqual(record["result"]["recovered_candidate"]["verified_phi"], 3)
        self.assertIn("| Verified Φ | INVALID: run did not finish", markdown)
        self.assertIn("| Recovered candidate | verified Φ 3", markdown)
