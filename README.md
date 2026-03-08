# localeval

Evaluate your local Ollama models on structured task suites — math, reasoning, coding, and general knowledge. Scores responses automatically and produces a leaderboard + markdown report.

No API keys. No internet. Just Ollama.

![demo](https://raw.githubusercontent.com/user/localeval/main/demo.gif)

## What it does

- Runs 34 built-in questions across 4 suites against any/all of your local Ollama models
- Scores answers automatically (numeric extraction, keyword matching)
- Handles reasoning models with `<think>...</think>` blocks (deepseek-r1, qwq, etc.)
- Shows a ranked leaderboard with per-suite breakdown and tokens/sec
- Saves a markdown report you can share or commit

## Example output

```
                           🏆  Leaderboard
╭──────┬───────────────────┬──────────────┬──────┬───────────┬────────┬─────────┬───────────╮
│ Rank │ Model             │      Overall │ Math │ Reasoning │ Coding │ General │ Avg tok/s │
├──────┼───────────────────┼──────────────┼──────┼───────────┼────────┼─────────┼───────────┤
│  🥇  │ llama3.3:latest   │  34/34 (100%)│ 10/10│       8/8 │    6/6 │   10/10 │      28.4 │
│  🥈  │ deepseek-r1:latest│   32/34 (94%)│ 10/10│       8/8 │    4/6 │   10/10 │      67.7 │
╰──────┴───────────────────┴──────────────┴──────┴───────────┴────────┴─────────┴───────────╘
```

## Requirements

- Python 3.11+
- Ollama running locally (`ollama serve`)
- `pip install requests rich`

## Installation

```bash
git clone https://github.com/you/localeval
cd localeval
pip install -e .
```

Or just run directly:

```bash
python localeval.py run
```

## Usage

```bash
# Evaluate all local models on all suites
python localeval.py run

# Specific models
python localeval.py run --models "deepseek-r1:latest,llama3.3:latest"

# Specific suites
python localeval.py run --suites "math,coding"

# Show per-question breakdown
python localeval.py run --detail

# Custom output path
python localeval.py run --output results/my_run.md

# Skip saving report
python localeval.py run --no-report

# Also dump JSON
python localeval.py run --json

# List your local models
python localeval.py list

# Show available suites
python localeval.py suites
```

## Eval suites

| Suite | Questions | What it tests |
|-------|-----------|---------------|
| `math` | 10 | Arithmetic, percentages, word problems — numeric extraction |
| `reasoning` | 8 | Syllogisms, logic, bat-and-ball, sorting — keyword matching |
| `coding` | 6 | Python functions, one-liners — code structure checks |
| `general` | 10 | Capital cities, science facts, history — keyword matching |

## Scoring

- **numeric** — extracts the final number from the response, allows 1% tolerance
- **contains_any** — response must contain at least one of the expected strings
- **contains_all** — response must contain all expected strings
- **exact** — exact string match after stripping and lowercasing

Reasoning model support: `<think>...</think>` and `<thinking>...</thinking>` blocks are stripped before scoring, and unclosed think blocks (from token limits) are handled gracefully.

## Notes

- Temperature is set to 0 for reproducibility
- Each question allows up to 2048 output tokens
- Cloud/remote Ollama models (e.g. `glm-5:cloud`) are skipped unless explicitly specified
- The tool works best with instruction-tuned models

## License

MIT
