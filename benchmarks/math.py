"""Math track: maximizing stable matchings.

The prompt is docs/math/math_<MATH_PROMPT_VERSION>.md, filled in with str.format.
Settings come from MATH_* in .env; a run's [run.settings] in runs.toml overrides them.
"""

import itertools
import json
import re
from pathlib import Path

from report import fenced

PROMPT_DIR = Path(__file__).resolve().parent.parent / "docs" / "math"

SETTINGS = {
    "prompt_version": ("MATH_PROMPT_VERSION", str),
    "order": ("MATH_ORDER", int),
    "target": ("MATH_TARGET", int),
    "previous_best": ("MATH_PREVIOUS_BEST", int),
    "wall_clock_min": ("MATH_WALL_CLOCK_MIN", float),
    "max_output_tokens": ("MATH_MAX_OUTPUT_TOKENS", int),
    "max_tool_calls": ("MATH_MAX_TOOL_CALLS", int),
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


def extract_answer(run):
    """The fenced JSON block from the model's final response, or None."""
    if not run["responses"]:
        return None
    final_text = "\n".join(
        b["text"] for b in run["responses"][-1]["blocks"] if b["type"] == "text"
    )
    blocks = re.findall(r"```json\s*(.*?)```", final_text, re.DOTALL)
    if not blocks:
        return None
    try:
        return json.loads(blocks[-1])
    except json.JSONDecodeError:
        return None


def validate_profile(answer, n):
    """Problems with the profile's structure; empty means valid."""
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
    expected = list(range(1, n + 1))
    for i, row in enumerate(men):
        if sorted(row) != expected:
            problems.append(f"men row {i} is not a permutation of 1..{n}")
    for j in range(n):
        if sorted(women[i][j] for i in range(n)) != expected:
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
        "contamination_hits": contamination_hits(run),
    }
    if answer is None:
        result["invalid_reason"] = (
            "format failure: no parseable JSON block in the final response"
        )
        return result
    result["claimed_phi"] = answer.get("claimed_stable_matchings")
    problems = validate_profile(answer, config["order"])
    if problems:
        result["invalid_reason"] = "; ".join(problems)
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
    return [
        ("Verified Φ", verified),
        ("Claimed Φ", result["claimed_phi"]),
        ("Tier (n=7 ladder)", result["tier"]),
        ("Flags", flag_summary(config, run, result)),
    ]


def answer_markdown(result):
    """The submitted-profile section of run.md; empty when there is no answer."""
    answer = result["answer"]
    if not answer:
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
    if result["escalate"]:
        line += f"\n*** Verified Φ above {config['target']}. Escalate to Dr. Marks. ***"
    return line
