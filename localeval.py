#!/usr/bin/env python3
"""
localeval — evaluate your local Ollama models on structured task suites.
Usage:
    python localeval.py run [--models m1,m2] [--suite math,reasoning,coding,general]
    python localeval.py list
    python localeval.py suites
"""

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import requests
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
from rich.table import Table
from rich import box

OLLAMA_BASE = "http://localhost:11434"
console = Console()


def _jevkit():
    try:
        import jevkit; return jevkit
    except ImportError:
        import os, sys
        p = os.path.expanduser('~/typesafe-mcp')
        if p not in sys.path: sys.path.insert(0, p)
        import jevkit; return jevkit


# Judge backend for correctness: "rule" (default) or "jev". Set by `run --judge`.
JUDGE = "rule"


# ---------------------------------------------------------------------------
# Eval data
# ---------------------------------------------------------------------------

@dataclass
class Eval:
    id: str
    suite: str
    question: str
    # Ground truth used by the scorer
    answer: str | list[str]
    # How to score: "numeric", "exact", "contains_all", "contains_any"
    score_type: str
    # Human-readable hint shown in reports
    hint: str = ""
    # Prompt template (if None, just send the question directly)
    system: str = ""


EVALS: list[Eval] = [
    # ── Math ────────────────────────────────────────────────────────────────
    Eval("math-01", "math", "What is 247 + 583? Answer with only the number.", "830", "numeric"),
    Eval("math-02", "math", "What is 17 × 23? Answer with only the number.", "391", "numeric"),
    Eval("math-03", "math", "What is 144 ÷ 12? Answer with only the number.", "12", "numeric"),
    Eval("math-04", "math", "What is 15% of 200? Answer with only the number.", "30", "numeric"),
    Eval("math-05", "math", "A train travels at 60 mph for 2.5 hours. How many miles does it travel? Answer with only the number.", "150", "numeric"),
    Eval("math-06", "math", "What is the square root of 169? Answer with only the number.", "13", "numeric"),
    Eval("math-07", "math", "What is 2 to the power of 8? Answer with only the number.", "256", "numeric"),
    Eval("math-08", "math", "If you have 3 apples and buy 4 more, then give away 2, how many do you have? Answer with only the number.", "5", "numeric"),
    Eval("math-09", "math", "What is 1000 - 378? Answer with only the number.", "622", "numeric"),
    Eval("math-10", "math", "What is 7 × 8 × 2? Answer with only the number.", "112", "numeric"),

    # ── Reasoning ───────────────────────────────────────────────────────────
    Eval("reason-01", "reasoning",
         "All humans are mortal. Socrates is a human. Is Socrates mortal? Answer with only Yes or No.",
         ["yes"], "contains_any"),
    Eval("reason-02", "reasoning",
         "If A is greater than B, and B is greater than C, is A greater than C? Answer with only Yes or No.",
         ["yes"], "contains_any"),
    Eval("reason-03", "reasoning",
         "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost in cents? Answer with only the number.",
         "5", "numeric"),
    Eval("reason-04", "reasoning",
         "Which word is the odd one out: cat, dog, rose, hamster? Answer with only the word.",
         ["rose"], "contains_any"),
    Eval("reason-05", "reasoning",
         "Arrange these words in alphabetical order and give them comma-separated: banana, apple, cherry",
         ["apple, banana, cherry"], "contains_any"),
    Eval("reason-06", "reasoning",
         "If today is Wednesday, what day will it be in 10 days? Answer with only the day name.",
         ["saturday"], "contains_any"),
    Eval("reason-07", "reasoning",
         "You have a 3-litre jug and a 5-litre jug. How do you measure exactly 4 litres? "
         "Answer in 1-2 sentences.",
         ["3", "5", "4"], "contains_all", hint="Should reference 3L, 5L, 4L"),
    Eval("reason-08", "reasoning",
         "Is the following argument valid? 'All birds can fly. Penguins are birds. Therefore penguins can fly.' "
         "Answer with Valid or Invalid and a one-sentence reason.",
         ["valid"], "contains_any", hint="Logically valid but unsound"),

    # ── Coding ──────────────────────────────────────────────────────────────
    Eval("code-01", "coding",
         "Write a Python function named `factorial` that returns the factorial of n using recursion. "
         "Return only the code, no explanation.",
         ["def factorial", "return"], "contains_all"),
    Eval("code-02", "coding",
         "Write a Python one-liner that reverses a string called `s`. Return only the code, no explanation.",
         ["[::-1]", "reversed"], "contains_any"),
    Eval("code-03", "coding",
         "Write a Python function named `is_palindrome` that returns True if a string is a palindrome. "
         "Return only the code.",
         ["def is_palindrome", "return"], "contains_all"),
    Eval("code-04", "coding",
         "Write a Python function named `fibonacci` that returns the nth Fibonacci number. "
         "Return only the code.",
         ["fibonacci", "return"], "contains_all"),
    Eval("code-05", "coding",
         "Write a Python list comprehension that generates a list of squares of even numbers from 0 to 20. "
         "Store it in a variable called `result`. Return only the code, no explanation.",
         ["**2", "x*x", "i**2", "i*i", "n**2", "n*n"], "contains_any"),
    Eval("code-06", "coding",
         "Write a Python function that takes a list of numbers and returns their average. "
         "Return only the code.",
         ["def ", "sum(", "len(", "return"], "contains_all"),

    # ── General knowledge ───────────────────────────────────────────────────
    Eval("gen-01", "general", "What is the capital of France? Answer with only the city name.", ["paris"], "contains_any"),
    Eval("gen-02", "general", "What is the chemical symbol for water? Answer with only the symbol.", ["h2o"], "contains_any"),
    Eval("gen-03", "general", "How many planets are in our solar system? Answer with only the number.", "8", "numeric"),
    Eval("gen-04", "general", "What is the speed of light in m/s, approximately? Answer with only the number (no units).", "299792458", "numeric", hint="Accept ±1%"),
    Eval("gen-05", "general", "Who wrote Romeo and Juliet? Answer with only the name.", ["shakespeare"], "contains_any"),
    Eval("gen-06", "general", "What is the largest planet in our solar system? Answer with only the planet name.", ["jupiter"], "contains_any"),
    Eval("gen-07", "general", "In what year did World War II end? Answer with only the year.", "1945", "numeric"),
    Eval("gen-08", "general", "What is the atomic number of carbon? Answer with only the number.", "6", "numeric"),
    Eval("gen-09", "general", "What programming language was created by Guido van Rossum? Answer with only the language name.", ["python"], "contains_any"),
    Eval("gen-10", "general", "How many sides does a hexagon have? Answer with only the number.", "6", "numeric"),
]

SUITES = {
    "math": [e for e in EVALS if e.suite == "math"],
    "reasoning": [e for e in EVALS if e.suite == "reasoning"],
    "coding": [e for e in EVALS if e.suite == "coding"],
    "general": [e for e in EVALS if e.suite == "general"],
}


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _extract_number(text: str) -> float | None:
    """Pull the last number (int or float) from a string — the final answer."""
    text = text.strip().replace(",", "")
    matches = re.findall(r"-?\d+(?:\.\d+)?", text)
    if matches:
        try:
            return float(matches[-1])
        except ValueError:
            return None
    return None


def _strip_think(text: str) -> str:
    """Remove <think>...</think> (and <thinking>...) blocks from reasoning models."""
    # Remove complete think blocks
    text = re.sub(r"<think(?:ing)?>.*?</think(?:ing)?>", "", text, flags=re.DOTALL)
    # Remove unclosed think blocks (model ran out of tokens mid-reasoning)
    text = re.sub(r"<think(?:ing)?>.*$", "", text, flags=re.DOTALL)
    return text.strip()


def score(ev: Eval, response: str) -> tuple[bool, str]:
    """Return (passed, detail)."""
    cleaned = _strip_think(response)
    r = cleaned.strip().lower()

    if ev.score_type == "numeric":
        got = _extract_number(r)
        expected = _extract_number(ev.answer if isinstance(ev.answer, str) else ev.answer[0])
        if got is None or expected is None:
            return False, f"expected {expected}, got no number"
        # Allow 1% tolerance for large numbers
        tol = max(1.0, abs(expected) * 0.01)
        ok = abs(got - expected) <= tol
        return ok, f"expected {expected}, got {got}"

    elif ev.score_type == "exact":
        expected = ev.answer if isinstance(ev.answer, str) else ev.answer[0]
        ok = r == expected.lower().strip()
        return ok, f"expected '{expected}', got '{r[:50]}'"

    elif ev.score_type == "contains_any":
        answers = [ev.answer] if isinstance(ev.answer, str) else ev.answer
        for a in answers:
            if a.lower() in r:
                return True, f"found '{a}'"
        return False, f"expected one of {answers}, got '{r[:80]}'"

    elif ev.score_type == "contains_all":
        answers = [ev.answer] if isinstance(ev.answer, str) else ev.answer
        missing = [a for a in answers if a.lower() not in r]
        if not missing:
            return True, "all keywords found"
        return False, f"missing: {missing}"

    return False, "unknown score type"


def score_dispatch(ev: Eval, response: str) -> tuple[bool, str]:
    """Route correctness through the selected judge backend.

    Default ("rule") uses the untouched rule-based score(). With JUDGE == "jev"
    correctness comes from jevkit.answer_matches(); if that raises (network or
    import failure) we fall back to the rule-based score() and note it.
    """
    if JUDGE == "jev":
        try:
            result = _jevkit().answer_matches(ev.question, response, ev.answer)
            return bool(result["correct"]), f"jev {result['value']:.2f}"
        except Exception as e:
            passed, detail = score(ev, response)
            return passed, f"{detail} [jev failed: {type(e).__name__}; fell back to rule]"
    return score(ev, response)


# ---------------------------------------------------------------------------
# Ollama API
# ---------------------------------------------------------------------------

def list_models() -> list[str]:
    try:
        resp = requests.get(f"{OLLAMA_BASE}/api/tags", timeout=5)
        resp.raise_for_status()
        data = resp.json()
        return [m["name"] for m in data.get("models", [])]
    except Exception as e:
        console.print(f"[red]Cannot reach Ollama at {OLLAMA_BASE}: {e}[/red]")
        sys.exit(1)


def query_model(model: str, prompt: str, system: str = "", timeout: int = 120) -> tuple[str, float, int]:
    """Returns (response_text, tokens_per_sec, total_tokens)."""
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0, "num_predict": 2048},
    }
    if system:
        payload["system"] = system

    t0 = time.monotonic()
    try:
        resp = requests.post(
            f"{OLLAMA_BASE}/api/generate",
            json=payload,
            timeout=timeout,
        )
        resp.raise_for_status()
    except requests.Timeout:
        return "[TIMEOUT]", 0.0, 0
    except Exception as e:
        return f"[ERROR: {e}]", 0.0, 0

    elapsed = time.monotonic() - t0
    data = resp.json()
    text = data.get("response", "")
    eval_count = data.get("eval_count", 0)
    tps = eval_count / elapsed if elapsed > 0 else 0.0
    return text, tps, eval_count


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class EvalResult:
    eval_id: str
    suite: str
    passed: bool
    detail: str
    response: str
    tps: float
    tokens: int
    latency_s: float = 0.0


@dataclass
class ModelResult:
    model: str
    results: list[EvalResult] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def score_pct(self) -> float:
        return 100 * self.passed / self.total if self.total else 0.0

    @property
    def avg_tps(self) -> float:
        tps_vals = [r.tps for r in self.results if r.tps > 0]
        return sum(tps_vals) / len(tps_vals) if tps_vals else 0.0

    def suite_score(self, suite: str) -> tuple[int, int]:
        suite_results = [r for r in self.results if r.suite == suite]
        return sum(1 for r in suite_results if r.passed), len(suite_results)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_evals(models: list[str], evals: list[Eval]) -> list[ModelResult]:
    all_results: list[ModelResult] = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[cyan]{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        for model in models:
            model_result = ModelResult(model=model)
            task = progress.add_task(f"[green]{model}", total=len(evals))

            for ev in evals:
                progress.update(task, description=f"[green]{model}[/] → [dim]{ev.id}[/]")
                t0 = time.monotonic()
                response, tps, tokens = query_model(model, ev.question, system=ev.system)
                latency = time.monotonic() - t0
                passed, detail = score_dispatch(ev, response)
                model_result.results.append(EvalResult(
                    eval_id=ev.id,
                    suite=ev.suite,
                    passed=passed,
                    detail=detail,
                    response=response.strip()[:200],
                    tps=tps,
                    tokens=tokens,
                    latency_s=latency,
                ))
                progress.advance(task)

            all_results.append(model_result)

    return all_results


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_leaderboard(results: list[ModelResult], suites_run: list[str]):
    console.print()
    table = Table(title="🏆  Leaderboard", box=box.ROUNDED, show_header=True, header_style="bold magenta")
    table.add_column("Rank", style="bold", justify="right", width=6)
    table.add_column("Model", style="cyan", no_wrap=True)
    table.add_column("Overall", justify="right", width=10)
    for s in suites_run:
        table.add_column(s.capitalize(), justify="right", width=10)
    table.add_column("Avg tok/s", justify="right", width=10)

    sorted_results = sorted(results, key=lambda r: r.score_pct, reverse=True)
    for rank, mr in enumerate(sorted_results, 1):
        medal = {1: "🥇", 2: "🥈", 3: "🥉"}.get(rank, str(rank))
        pct = mr.score_pct
        style = "green" if pct >= 70 else ("yellow" if pct >= 40 else "red")
        row = [
            medal,
            mr.model,
            f"[{style}]{mr.passed}/{mr.total} ({pct:.0f}%)[/{style}]",
        ]
        for s in suites_run:
            p, t = mr.suite_score(s)
            pct_s = 100 * p / t if t else 0
            c = "green" if pct_s >= 70 else ("yellow" if pct_s >= 40 else "red")
            row.append(f"[{c}]{p}/{t}[/{c}]")
        row.append(f"{mr.avg_tps:.1f}" if mr.avg_tps > 0 else "—")
        table.add_row(*row)

    console.print(table)


def print_detail(results: list[ModelResult]):
    for mr in results:
        console.print()
        t = Table(
            title=f"Detail: {mr.model}",
            box=box.SIMPLE_HEAVY,
            show_header=True,
            header_style="bold blue",
        )
        t.add_column("ID", width=12)
        t.add_column("Suite", width=10)
        t.add_column("Pass", width=6)
        t.add_column("Detail", width=40)
        t.add_column("tok/s", justify="right", width=8)

        for r in mr.results:
            icon = "[green]✓[/]" if r.passed else "[red]✗[/]"
            t.add_row(r.eval_id, r.suite, icon, r.detail, f"{r.tps:.1f}" if r.tps > 0 else "—")
        console.print(t)


def save_markdown(results: list[ModelResult], suites_run: list[str], output_path: Path):
    sorted_results = sorted(results, key=lambda r: r.score_pct, reverse=True)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")

    lines = [
        f"# localeval Report — {ts}",
        "",
        f"**Suites**: {', '.join(suites_run)}  ",
        f"**Models evaluated**: {len(results)}  ",
        f"**Total questions**: {results[0].total if results else 0}  ",
        "",
        "## Leaderboard",
        "",
        "| Rank | Model | Score | " + " | ".join(s.capitalize() for s in suites_run) + " | Avg tok/s |",
        "|------|-------|-------|" + "|".join("---" for _ in suites_run) + "|-----------|",
    ]

    for rank, mr in enumerate(sorted_results, 1):
        suite_cols = []
        for s in suites_run:
            p, t = mr.suite_score(s)
            suite_cols.append(f"{p}/{t}")
        tps_str = f"{mr.avg_tps:.1f}" if mr.avg_tps > 0 else "—"
        lines.append(
            f"| {rank} | `{mr.model}` | {mr.passed}/{mr.total} ({mr.score_pct:.0f}%) | "
            + " | ".join(suite_cols)
            + f" | {tps_str} |"
        )

    lines += ["", "## Detailed Results", ""]
    for mr in sorted_results:
        lines += [f"### {mr.model}", ""]
        lines += ["| ID | Suite | Pass | Detail |", "|---|---|---|---|"]
        for r in mr.results:
            icon = "✓" if r.passed else "✗"
            lines.append(f"| {r.eval_id} | {r.suite} | {icon} | {r.detail} |")
        lines.append("")

    output_path.write_text("\n".join(lines))
    console.print(f"\n[dim]Report saved → {output_path}[/dim]")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def cmd_list(_args):
    models = list_models()
    console.print(Panel(
        "\n".join(f"  • {m}" for m in models),
        title="[bold cyan]Local Ollama Models[/bold cyan]",
        border_style="cyan",
    ))


def cmd_suites(_args):
    console.print(Panel(
        "\n".join(
            f"  [bold]{name}[/bold]  ({len(evs)} questions)  — "
            + ", ".join(set(e.score_type for e in evs))
            for name, evs in SUITES.items()
        ),
        title="[bold cyan]Available Eval Suites[/bold cyan]",
        border_style="cyan",
    ))


def cmd_run(args):
    # Select judge backend (default "rule" leaves behavior unchanged)
    global JUDGE
    JUDGE = getattr(args, "judge", "rule")

    # Resolve models
    available = list_models()
    if args.models:
        models = [m.strip() for m in args.models.split(",")]
        bad = [m for m in models if m not in available]
        if bad:
            console.print(f"[red]Unknown models: {bad}\nAvailable: {available}[/red]")
            sys.exit(1)
    else:
        models = available

    # Resolve suites
    suite_names = [s.strip() for s in args.suites.split(",")] if args.suites else list(SUITES.keys())
    bad_suites = [s for s in suite_names if s not in SUITES]
    if bad_suites:
        console.print(f"[red]Unknown suites: {bad_suites}\nAvailable: {list(SUITES.keys())}[/red]")
        sys.exit(1)

    evals_to_run = []
    for s in suite_names:
        evals_to_run.extend(SUITES[s])

    console.print(Panel(
        f"[bold]Models:[/bold] {', '.join(models)}\n"
        f"[bold]Suites:[/bold] {', '.join(suite_names)}\n"
        f"[bold]Questions:[/bold] {len(evals_to_run)} × {len(models)} = {len(evals_to_run) * len(models)} total queries",
        title="[bold green]localeval[/bold green]",
        border_style="green",
    ))

    results = run_evals(models, evals_to_run)

    print_leaderboard(results, suite_names)

    if args.detail:
        print_detail(results)

    if args.output:
        out = Path(args.output)
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = Path(f"localeval_{ts}.md")

    if not args.no_report:
        save_markdown(results, suite_names, out)

    # Print raw JSON if requested
    if args.json:
        raw = []
        for mr in results:
            raw.append({
                "model": mr.model,
                "score_pct": round(mr.score_pct, 1),
                "passed": mr.passed,
                "total": mr.total,
                "avg_tps": round(mr.avg_tps, 2),
                "results": [
                    {"id": r.eval_id, "suite": r.suite, "passed": r.passed, "detail": r.detail}
                    for r in mr.results
                ],
            })
        console.print_json(json.dumps(raw, indent=2))


def main():
    parser = argparse.ArgumentParser(
        description="localeval — evaluate local Ollama models on structured task suites"
    )
    sub = parser.add_subparsers(dest="cmd")

    # list
    sub.add_parser("list", help="List available Ollama models")

    # suites
    sub.add_parser("suites", help="Show available eval suites")

    # run
    run_p = sub.add_parser("run", help="Run evaluations")
    run_p.add_argument(
        "--models", "-m",
        help="Comma-separated model names to evaluate (default: all local models)",
    )
    run_p.add_argument(
        "--suites", "-s",
        help="Comma-separated suites to run: math,reasoning,coding,general (default: all)",
    )
    run_p.add_argument("--detail", "-d", action="store_true", help="Print per-question breakdown")
    run_p.add_argument("--output", "-o", help="Output markdown report path")
    run_p.add_argument("--no-report", action="store_true", help="Skip saving markdown report")
    run_p.add_argument("--json", action="store_true", help="Also print JSON to stdout")
    run_p.add_argument(
        "--judge", choices=["rule", "jev"], default="rule",
        help="Correctness backend: 'rule' (default, string/numeric matching) or "
             "'jev' (semantic judge via jevkit; falls back to rule on error)",
    )

    args = parser.parse_args()

    dispatch = {"list": cmd_list, "suites": cmd_suites, "run": cmd_run}
    if args.cmd in dispatch:
        dispatch[args.cmd](args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
