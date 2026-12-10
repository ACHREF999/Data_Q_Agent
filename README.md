# Data-Quality Agent

An autonomous LLM agent that cleans tabular data. It gets a dirty table it has never seen before. It investigates the table, forms hypotheses about errors, repairs what the evidence supports, verifies every repair and reports the rest for a human. It is evaluated cell by cell on the six [UniClean](https://github.com/qzkinhit/UniClean-bench-Result) benchmark datasets (hospital, flights, beers, rayyan, tax, soccer).

**Core idea: the LLM decides, Python acts.** The model never touches the data and never writes code. It can only call 17 generic, tested Python tools with strictly validated arguments.

---

## Quick start

```bash
pip install -r requirements.txt          # Python 3.10+
python scripts/download_data.py          # -> data/dirty/ and data/ground_truth/
```

Create a `.env` file in the project root. Any OpenAI-compatible provider works (OpenRouter, Groq, Gemini, OpenAI, Ollama…):

```ini
DQ_LLM_BASE_URL=https://openrouter.ai/api/v1   # leave empty for OpenAI
DQ_LLM_API_KEY=your-key
DQ_LLM_MODEL=model-name                        # must support tool calling
# optional
DQ_LLM_TEMPERATURE=0         # default 0, for repeatable runs
DQ_LLM_REASONING=medium      # low | medium | high: ask the model to think first
DQ_LLM_MIN_INTERVAL=13       # minimum seconds between calls (free tiers)
```

Check the setup, then run:

```bash
python scripts/check_llm.py                          # can the key/model do tool calling?
python run.py --method agent    --dataset hospital   # the agent (max 60 LLM requests)
python run.py --method fixed    --dataset all        # baseline: fixed rule pipeline, no LLM
python run.py --method one_shot --dataset beers      # baseline: a single LLM call
```

Options: `--max-steps N` (default 60), `--out DIR` (default `runs`).
Tests (no LLM needed): `python -m tests.test_verification` and `python -m tests.test_loop_plumbing`.

### Outputs: `runs/<method>/<dataset>/`

| File | Content |
|---|---|
| `repaired.csv` | the cleaned table |
| `metrics.json` | repair precision / recall / F1, changed cells, **damaged correct cells**, flag precision |
| `run_info.json` | model, token usage (including reasoning tokens) |
| `trace.jsonl` | agent only: every turn, tool call and result |
| `report.md` | agent only: hypotheses, repairs with evidence, flagged rows |

---

## How it works

```
run.py ── loads ONLY data/dirty/<name>.csv into a ToolContext (working copy + untouched original + repair log)
  │
  ▼
agent loop (agent/loop.py), up to 60 turns:
  LLM picks a tool ─► registry validates args and runs it in Python ─► result goes back to the LLM
  stops when: `finish` is accepted │ budget used │ 3 idle turns │ fatal LLM error
  │
  ▼
safety net: every repair that is not verified is rolled back
  │
  ▼
run.py saves repaired.csv, THEN loads the ground truth and scores it
```

**1. Investigation tools.** The tools are generic: they take any column name and know nothing about any dataset.
- *Look:* `profile_dataset`, `profile_column`, `get_distinct_values`, `query_rows`, `group_summary`
- *Find patterns:* `find_dependencies`, `check_dependency`, `find_similar_values`
- *Repair:* `preview_repair`, `apply_repair`, `verify_repair`, `rollback_repair`
- *Notebook:* `record_hypothesis`, `update_hypothesis`, `flag_for_human`, `get_notebook`, `finish`

The main source of evidence is **functional dependencies**. `A → B` means "rows with the same A should have the same B". If 17 rows of a zip code say `birmingham` and 1 says `birmingxam`, the majority is evidence. The agent discovers these dependencies itself and gets no rule files.

**2. Repairs are a form, not code.** A repair is a `RepairPlan` (JSON, validated by Pydantic) linked to a recorded hypothesis. It uses only 4 operations:
`map_values` (exact replacements), `transform` (strip/case/regex…), `fill_from_dependency` (the group's clear majority, at least 60% of a group of at least 3 rows) and `set_value` (only on selected rows). It also states **postconditions** that must hold afterwards. Because a plan is data, it can be previewed, verified and undone.

**3. Repair lifecycle.** `record_hypothesis → preview_repair → apply_repair → automatic verification`.
- The *preview* lists the exact cell changes and warns about risky plans, such as rewriting more than 20% of a column, repeating a plan that already failed, or an ambiguous mapping. It also predicts the verification verdict.
- *Apply* refuses a stale preview, logs every changed cell (old value, new value, hypothesis), then verifies. The model cannot skip the verification.

**4. Verification (`tools/verify.py`).** All 5 checks must pass:
1. the logged changes are present in the table;
2. no cell changed without a logged repair;
3. the model's own postconditions hold;
4. **collateral check:** no other strong dependency (confidence ≥ 0.95) got clearly worse;
5. **format check:** a format used by at least 5% of a column cannot be mostly rewritten.

Checks 4 and 5 are independent of the model. Each was added after a real failure: a repair that passed its own test but would have damaged 704 correct soccer cells, and zip codes "fixed" from outside knowledge in tax.

**5. Safety nets.** `finish` is refused while any repair is unverified or any hypothesis is still open. Unverified repairs are rolled back in a `finally:` block, so only verified changes reach `repaired.csv`, even after a crash. When the evidence is ambiguous, the agent uses `flag_for_human` instead of guessing: **a damaged correct cell is worse than a missed error.**

**6. Robust plumbing.** The tool registry never raises. Bad JSON, invalid arguments or a tool bug come back to the model as an error message it can act on. Old tool results are trimmed to fit the context window. A nudge breaks repetitive loops, and a warning comes 3 turns before the budget runs out.

### Fair comparison

All three methods use the same tools and the same repair executor, so they differ only in **who makes the decisions**:

| | Fixed pipeline | One-shot LLM | Agent |
|---|---|---|---|
| Decides | fixed rules | LLM, once | LLM, step by step |
| Verification / undo | no | no | yes |

### Design rules

- **The ground truth is never visible:** `run.py` loads it only after cleaning has finished.
- **No LLM-generated code** is executed.
- **No hardcoding:** no dataset names, columns or cleaning recipes in the tools or the prompt.
- **Hard cap of 60 LLM requests per run**, retries included.
- **Held-out evaluation:** hospital, flights, tax and soccer were used during development; beers and rayyan are held out.

---

## Project layout

```
run.py              entry point: run a method on a dataset, then evaluate it
agent/              loop.py (agent loop), llm.py (client), prompts.py, state.py (hypotheses, flags),
                    meta_tools.py (notebook + finish), report.py
tools/              the 17 tools: profiling, dependencies, similarity, repair, verify, registry
baselines/          fixed_pipeline.py, one_shot_llm.py
evaluation/         evaluate.py: cell-level metrics against the ground truth
scripts/            download_data.py, check_llm.py
tests/              verification and loop tests (no LLM)
docs/               CODE_GUIDE.md (detailed walkthrough), BUILD_BOOK*.md (design story)
```


For more detail, see [docs/CODE_GUIDE.md](docs/CODE_GUIDE.md), which follows one run step by step and explains each design choice. For the class presentation, checkout [DATA_Q_AGENT_SLIDES](https://canva.link/6x327mlb4zlhoj6).

GG!