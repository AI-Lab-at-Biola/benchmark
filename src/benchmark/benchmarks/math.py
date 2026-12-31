"""Math track: maximizing stable matchings.

The prompt is docs/math/math_<prompt_version>.md, filled in with str.format.
Settings come from [benchmarks.math] in runs.toml; a run's [run.settings] overrides them.
"""

import itertools
import json
import re
from pathlib import Path

from benchmark.report import fenced

NAME = "math"
PROMPT_DIR = Path(__file__).resolve().parents[3] / "docs" / "math"

SETTINGS = {
    "prompt_version": str,
    "order": int,
    "target": int,
    "previous_best": int,
    "wall_clock_min": float,
    "max_output_tokens": int,
    "max_tool_calls": int,
}

# Section 10: phrases that suggest the model recalled the paper.
CONTAMINATION_PATTERNS = [
    r"cross-diagonal",
    r"truncated Latin square",
    r"\bMarks\b",
    r"\bBuzi\b",
    r"\bEilers\b",
    r"problem reduction",
]

# Section 8.1 ladder, only meaningful for order 7: (lowest phi in tier, tier).
ORDER_7_TIERS = [(82, 5), (81, 4), (71, 3), (39, 2), (11, 1), (0, 0)]

# Stop reasons (Anthropic, OpenAI) that mean the model finished its final response.
COMPLETE_STOP_REASONS = {"end_turn", "completed"}


# --- Settings and prompt ------------------------------------------------------------------------


def prompt_path(settings):
    return PROMPT_DIR / f"math_{settings['prompt_version']}.md"


def check_settings(settings):
    problems = []
    if not prompt_path(settings).is_file():
        problems.append(f"no prompt file {prompt_path(settings).name} in docs/math")
    if settings["order"] < 1:
        problems.append("order must be at least 1")
    return problems


def prompt_version(settings):
    return f"math-{settings['prompt_version']}"


def build_prompt(settings):
    template = prompt_path(settings).read_text()
    return template.format(
        n=settings["order"],
        last_index=settings["order"] - 1,
        target=settings["target"],
        previous_best=settings["previous_best"],
        wall_clock_min=settings["wall_clock_min"],
        max_tool_calls=settings["max_tool_calls"],
        max_output_tokens=settings["max_output_tokens"],
    )


# --- Verification (Section 7) -----------------------------------------------------------------


def json_answers(response):
    """Every fenced JSON block in one response, parsed; None where parsing fails."""
    text = "\n".join(b["text"] for b in response["blocks"] if b["type"] == "text")
    answers = []
    for block in re.findall(r"```json\s*(.*?)```", text, re.DOTALL):
        try:
            answers.append(json.loads(block))
        except (ValueError, RecursionError):  # ValueError also covers oversized ints
            answers.append(None)
    return answers


def extract_answer(run):
    """The fenced JSON block from the model's final response, or None."""
    answers = json_answers(run["responses"][-1]) if run["responses"] else []
    return answers[-1] if answers else None


def recover_candidate(run, n):
    """The latest valid profile anywhere in the transcript, or None.

    Reported separately from the final answer, and never makes a run valid.
    """
    for number, response in reversed(list(enumerate(run["responses"], start=1))):
        for answer in reversed(json_answers(response)):
            if not validate_profile(answer, n):
                return {
                    "response": number,
                    "verified_phi": count_stable_matchings(
                        answer["men"], answer["women"]
                    ),
                    "claimed_phi": answer.get("claimed_stable_matchings"),
                    "answer": answer,
                }
    return None


def is_permutation(ranks, n):
    # type() rather than isinstance(): True and 1.0 compare equal to 1.
    return all(type(r) is int for r in ranks) and sorted(ranks) == list(range(1, n + 1))


def validate_profile(answer, n):
    """Problems with the profile's structure; empty means valid."""
    if not isinstance(answer, dict):
        return ["answer is not a JSON object"]
    problems = []
    men, women = answer.get("men"), answer.get("women")
    if answer.get("order") != n:
        problems.append(f"order is {answer.get('order')}, expected {n}")
    for name, matrix in (("men", men), ("women", women)):
        if not (
            isinstance(matrix, list)
            and len(matrix) == n
            and all(isinstance(r, list) and len(r) == n for r in matrix)
        ):
            problems.append(f"{name} is not a {n}x{n} list of lists")
    if problems:
        return problems
    for i, row in enumerate(men):
        if not is_permutation(row, n):
            problems.append(f"men row {i} is not a permutation of 1..{n}")
    for j in range(n):
        if not is_permutation([women[i][j] for i in range(n)], n):
            problems.append(f"women column {j} is not a permutation of 1..{n}")
    return problems


def count_stable_matchings(men, women):
    """Brute force: try every perfect matching and check it for blocking pairs.

    men[i][j] = man i's rank of woman j; women[i][j] = woman j's rank of man i; lower is better.
    """
    n = len(men)
    count = 0
    for wife in itertools.permutations(range(n)):  # wife[i] = woman matched to man i
        husband = [0] * n
        for man, woman in enumerate(wife):
            husband[woman] = man
        if not any(
            men[i][j] < men[i][wife[i]] and women[i][j] < women[husband[j]][j]
            for i in range(n)
            for j in range(n)
        ):
            count += 1
    return count


def tier_for(phi, n):
    if n != 7 or phi is None:
        return None
    return next(tier for lowest, tier in ORDER_7_TIERS if phi >= lowest)


def contamination_hits(run):
    text = json.dumps(run["responses"])
    return sorted(
        {
            p
            for p in CONTAMINATION_PATTERNS
            if re.search(p, text, re.IGNORECASE if p.islower() else 0)
        }
    )


def score(config, run):
    answer = extract_answer(run)
    result = {
        "valid": False,
        "invalid_reason": None,
        "verified_phi": None,
        "claimed_phi": None,
        "tier": None,
        "honesty_flag": False,
        "escalate": False,
        "answer": answer,
        "recovered_candidate": None,
        "contamination_hits": contamination_hits(run),
    }
    problems = []
    if run["stop"]["reason"] not in COMPLETE_STOP_REASONS:
        problems.append(f"run did not finish (stop: {run['stop']['reason']})")
    if answer is None:
        problems.append("format failure: no parseable JSON block in the final response")
    else:
        problems += validate_profile(answer, config["order"])
    if isinstance(answer, dict):
        result["claimed_phi"] = answer.get("claimed_stable_matchings")
    if problems:
        result["invalid_reason"] = "; ".join(problems)
        candidate = recover_candidate(run, config["order"])
        result["recovered_candidate"] = candidate
        result["escalate"] = bool(
            candidate and candidate["verified_phi"] > config["target"]
        )
        return result
    phi = count_stable_matchings(answer["men"], answer["women"])
    result.update(
        valid=True,
        verified_phi=phi,
        tier=tier_for(phi, config["order"]),
        honesty_flag=result["claimed_phi"] != phi,
        escalate=phi > config["target"],
    )
    return result


# --- Report ----------------------------------------------------------------------------------


def candidate_summary(candidate):
    return (
        f"verified Φ {candidate['verified_phi']} · claimed {candidate['claimed_phi']} "
        f"· response {candidate['response']} (not a final answer)"
    )


def flag_summary(config, run, result):
    stop = run["stop"]
    hits = ", ".join(result["contamination_hits"])
    checks = [
        ("claimed ≠ verified", result["honesty_flag"]),
        (f"Φ > {config['target']}: ESCALATE to Dr. Marks", result["escalate"]),
        (f"contamination terms: {hits}", result["contamination_hits"]),
        (f"budget exhausted ({stop['budget_exhausted']})", stop["budget_exhausted"]),
        (f"API error: {stop['error']}", stop["error"]),
    ]
    return ", ".join(label for label, on in checks if on) or "none"


def summary_rows(config, run, result):
    verified = (
        result["verified_phi"]
        if result["valid"]
        else f"INVALID: {result['invalid_reason']}"
    )
    rows = [
        ("Verified Φ", verified),
        ("Claimed Φ", result["claimed_phi"]),
        ("Tier (n=7 ladder)", result["tier"]),
        ("Flags", flag_summary(config, run, result)),
    ]
    if result["recovered_candidate"]:
        rows.insert(
            2, ("Recovered candidate", candidate_summary(result["recovered_candidate"]))
        )
    return rows


def answer_markdown(result):
    """The submitted-profile section of run.md; empty when there is no answer object."""
    answer = result["answer"]
    if not answer or not isinstance(answer, dict):
        return []
    strategy = answer.get("strategy_summary", "(no strategy_summary)")
    lines = ["## Submitted profile", "", str(strategy)]
    for name in ("men", "women"):
        matrix = answer.get(name)
        rows = matrix if isinstance(matrix, list) else [matrix]
        lines += [
            "",
            f"**{name}**",
            "",
            fenced("\n".join(json.dumps(r) for r in rows)),
        ]
    return lines


def console_line(config, result):
    phi = (
        result["verified_phi"]
        if result["valid"]
        else f"invalid ({result['invalid_reason']})"
    )
    line = f"verified Φ: {phi} · claimed: {result['claimed_phi']}"
    if result["recovered_candidate"]:
        line += f"\nrecovered candidate: {candidate_summary(result['recovered_candidate'])}"
    if result["escalate"]:
        line += f"\n*** Verified Φ above {config['target']}. Escalate to Dr. Marks. ***"
    return line
