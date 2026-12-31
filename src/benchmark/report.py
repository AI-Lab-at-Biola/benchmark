"""run.md: a summary table, the benchmark's own sections, the transcript and the prompt."""

import json
import re


def fenced(text, lang=""):
    """A Markdown code block whose fence can't collide with backticks inside the text."""
    longest = max((len(ticks) for ticks in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}{lang}\n{text.rstrip()}\n{fence}"


def truncated(text, max_lines=300):
    lines = text.splitlines()
    if len(lines) <= max_lines:
        return text
    hidden = len(lines) - max_lines
    return "\n".join(lines[:max_lines] + [f"... ({hidden} more lines in run.json)"])


def block_markdown(block):
    """Markdown lines for one transcript block; empty for blocks with nothing to show."""
    kind = block["type"]
    if kind == "thinking":
        if not block["text"]:
            return []
        quoted = "\n".join(f"> {line}" for line in block["text"].splitlines())
        return ["**Thinking**", "", quoted]
    if kind == "text":
        return ["**Model**", "", block["text"]]
    if kind == "tool_call":
        inp = block["input"]
        if block["tool"] == "bash_code_execution":
            return ["**Code** (bash)", "", fenced(str(inp.get("command")), "bash")]
        if block["tool"] == "code_interpreter":
            return ["**Code** (python)", "", fenced(str(inp.get("code")), "python")]
        if "file_text" in inp:
            path = str(inp.get("path", ""))
            lang = "python" if path.endswith(".py") else ""
            label = f"**Code** ({inp.get('command')} `{path}`)"
            return [label, "", fenced(inp["file_text"], lang)]
        return ["**Code**", "", fenced(json.dumps(inp, indent=2), "json")]
    if kind == "tool_output":
        if "stdout" in block:
            text = block["stdout"]
            if block["stderr"]:
                text += f"\n[stderr]\n{block['stderr']}"
            if block["return_code"] is None:
                label = f"**Output** ({block.get('status')})"
            else:
                label = f"**Output** (exit {block['return_code']})"
            return [label, "", fenced(truncated(text))]
        detail = block.get("editor") or block.get("error")
        return ["**Output**", "", fenced(json.dumps(detail, indent=2), "json")]
    return [f"**{kind}**", "", fenced(json.dumps(block, indent=2, default=str), "json")]


def run_summary_rows(config, run, prompt_version):
    """Summary rows every benchmark shares: stop reason, model, usage and budget."""
    usage = run["usage"]
    usage_note = " (usage incomplete)" if usage.get("incomplete") else ""
    rows = [
        ("Stop reason", run["stop"]["reason"]),
        (
            "Model (requested / served)",
            f"{config['provider']}: {config['model']} / {run['served_model']}",
        ),
        ("Effort · prompt version", f"{config['effort']} · {prompt_version}"),
        (
            "Tokens",
            f"input {usage['input']:,} · output {usage['output']:,} "
            f"(thinking {usage['thinking']:,}) · cache read {usage['cache_read']:,} "
            f"· cache write {usage['cache_write']:,}{usage_note}",
        ),
        (
            "Tool calls · wall-clock",
            f"{run['tool_calls']} · {run['wall_clock_min']} min",
        ),
        (
            "Budget",
            f"{config['wall_clock_min']:.0f} min · {config['max_tool_calls']} tool calls "
            f"· {config['max_output_tokens']:,} output tokens",
        ),
    ]
    if config["overrides"]:
        overrides = ", ".join(f"{k}={v}" for k, v in config["overrides"].items())
        rows.append(("runs.toml overrides", overrides))
    return rows


def write_markdown(path, title, summary, sections, prompt, run):
    lines = [f"# {title}", "", "## Summary", "", "| | |", "| --- | --- |"]
    for label, value in summary:
        cell = str(value).replace("|", "\\|")
        lines.append(f"| {label} | {cell} |")

    if sections:
        lines += ["", *sections]

    lines += [
        "",
        "## Transcript",
        "",
        "_Thinking is the provider's summarized reasoning, not the full chain of thought._",
    ]
    for number, response in enumerate(run["responses"], start=1):
        lines += ["", f"### Response {number} (stop: {response['stop_reason']})"]
        for block in response["blocks"]:
            block_lines = block_markdown(block)
            if block_lines:
                lines += ["", *block_lines]

    lines += ["", "## Appendix: prompt", "", fenced(prompt, "markdown")]
    path.write_text("\n".join(lines) + "\n")
