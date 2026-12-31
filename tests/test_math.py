import copy
import json
import tempfile
import unittest
from pathlib import Path

from benchmark import report
from benchmark.benchmarks import math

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
            result = math.score(CONFIG, run_record(fence(VALID), reason=reason))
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
                result = math.score(CONFIG, run)
                self.assertFalse(result["valid"])
                self.assertTrue(result["invalid_reason"])
                self.assertIsNone(result["recovered_candidate"])
                report.write_markdown(
                    Path(root) / "run.md",
                    "title",
                    math.summary_rows(CONFIG, run, result),
                    math.answer_markdown(result),
                    "prompt",
                    run,
                )

    def test_earlier_candidate_is_recovered_but_not_valid(self):
        for run in (
            run_record(fence(VALID), "still searching", reason="cut off"),
            run_record(fence(VALID), "```json\n{", reason="pause_turn"),
            run_record(fence(VALID), fence([])),
        ):
            result = math.score(CONFIG, run)
            self.assertFalse(result["valid"])
            self.assertIsNone(result["verified_phi"])
            self.assertEqual(
                result["recovered_candidate"],
                {"response": 1, "verified_phi": 3, "claimed_phi": 3, "answer": VALID},
            )

    def test_answer_in_cut_off_response_is_not_a_final_answer(self):
        result = math.score(CONFIG, run_record(fence(VALID), reason="cut off"))
        self.assertFalse(result["valid"])
        self.assertIn("did not finish", result["invalid_reason"])
        self.assertEqual(result["recovered_candidate"]["verified_phi"], 3)


if __name__ == "__main__":
    unittest.main()
