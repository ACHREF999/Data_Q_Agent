# How the code works: a short guide

This guide follows one run from start to finish, then explains the reasons behind the design.
Each section says **what** happens, **where** it is in the code, and **why** it was built that way.

---

## 1. The big picture in one picture

```
run.py
  │  loads data/dirty/<name>.csv   (ground truth is NOT loaded yet)
  ▼
ToolContext  ── df (working copy) + original (untouched copy) + repair log
  │
  ▼
run_agent()  (agent/loop.py)            up to 60 turns
  │   ┌──────────────────────────────────────────────┐
  │   │ 1. send the conversation to the LLM          │
  │   │ 2. LLM answers with a tool call               │
  │   │ 3. registry.execute() runs the tool in Python │
  │   │ 4. the result goes back into the conversation │
  │   └──────────────── repeat ──────────────────────┘
  │   ends when: finish is accepted / 60 turns / 3 idle turns / LLM error
  ▼
rollback_unverified()   safety net: undo every repair that was not verified
  │
  ▼
run.py saves repaired.csv, THEN loads the ground truth and scores it
```

The core idea: **the LLM decides, Python acts.** The model never touches the data and never writes
code. It can only pick from 17 tools with strict arguments. Every tool is plain Python that we wrote
and tested.

---

## 2. Step by step

### Step 1: `run.py` starts a run

```
python run.py --method agent --dataset hospital
```

- `run_one()` loads **only** the dirty file into a `ToolContext` ([tools/context.py](../tools/context.py)).
- It creates the LLM client, sets `llm.max_requests = max_steps` (hard cap: 60 requests), and calls `run_agent()`.
- When the agent is done, it saves `repaired.csv`. **Only then** does it load the ground truth and call `evaluate()`.

**Why:** the ground truth can't leak into the agent, because it isn't in memory while the agent runs.
That is the "ground truth never visible" rule, enforced by the order of the code rather than by a promise.

The same file also runs the two baselines (`--method fixed`, `--method one_shot`). They use the **same tools
and the same repair executor**, so the comparison is fair: the only difference is who makes the decisions.

### Step 2: the `ToolContext` holds all state

| Field | What it is |
|---|---|
| `df` | the working copy that repairs change |
| `original` | the untouched dirty data, used for diffs, verification and rollback |
| `previews` | repairs that were computed but not applied |
| `operations` | the repair log: every changed cell, its old value, its new value, and why |
| `data_version` | goes up by 1 on every change |

**Why:** keeping `original` means any change can be undone and explained. `data_version` stops an old
preview from being applied after the data has changed underneath it.

### Step 3: the loop (`run_agent` in [agent/loop.py](../agent/loop.py))

Each turn:

1. **Ask the LLM.** It gets the system prompt, the task, and the conversation so far
   (`llm.chat(_trim_old_results(messages), tools)`).
2. **Run the tool calls** it asks for, through `registry.execute()`.
3. **Add the results** to the conversation. The last result of a turn starts with `"turn": "12 of 60 used"`,
   so the model can see its clock.
4. **Check the stop conditions:** `finish` was accepted, or 3 turns in a row with no tool call.

Extra helpers inside the loop:

- **Context trimming** (`_trim_old_results`). Only the last 8 tool results are kept whole; older ones are cut to
  400 characters. Only the last 3 turns keep the model's reasoning.
  *Why:* without this, the conversation grows past the model's context window on long runs.
- **"3 turns left" warning** at turn 57. It tells the agent that unverified repairs will be undone.
  *Why:* without it, the agent ran out of turns in the middle of a repair.
- **Loop nudge.** If the same investigation tool is called 5 times in a row, the loop adds a message:
  "stop and take stock". *Why:* the model got stuck checking groups one by one on every dataset.
- **Error handling.** A malformed tool call becomes a message asking the agent to retry. A fatal error (quota, auth)
  stops the run cleanly, and the results are still saved.
- **`finally:` safety net.** Whatever happens, `rollback_unverified(ctx)` runs at the end.

### Step 4: the registry runs tools safely ([tools/registry.py](../tools/registry.py))

`registry.execute(name, arguments, ctx)` **never raises**. Every problem comes back as `{"error": ...}`:

- unknown tool → the error lists the real tool names;
- invalid JSON → an error;
- arguments that fail the Pydantic model → an error with details. If a number is **just over** its limit
  (for example `limit: 500` when the max is 200), it is clamped to the limit and the result notes it;
- a bug inside a tool → `"Internal tool error"`, and the run continues.

Results are capped at 9,000 characters, with the important keys first.

**Why:** an LLM makes small mistakes all the time. Each crash or wasted turn costs part of a 60-request budget.
The registry turns mistakes into feedback the model can learn from within the run.

### Step 5: the 17 tools ([tools/__init__.py](../tools/__init__.py))

| Group | Tools | Changes data? |
|---|---|---|
| **Look** | `profile_dataset`, `profile_column`, `get_distinct_values`, `query_rows`, `group_summary` | no |
| **Find patterns** | `find_dependencies`, `check_dependency`, `find_similar_values` | no |
| **Repair** | `preview_repair`, `apply_repair`, `rollback_repair`, `verify_repair` | yes |
| **Notebook** | `record_hypothesis`, `update_hypothesis`, `flag_for_human`, `get_notebook`, `finish` | no (agent state only) |

The tools are **generic**: they take any column name, and nothing in them knows about "hospital" or "zip codes".
That is the "no hardcoding" rule.

Many tools accept up to 6 columns in one call (`profile_column`, `check_dependency`), and `group_summary` covers
every group at once. *Why:* the free model makes one tool call per turn, so each call should do as much as possible.

---

## 3. The repair lifecycle: the heart of the system

A repair is never one step. It always goes through this path:

```
record_hypothesis ──► preview_repair ──► apply_repair ──► (automatic) verification
   "I think X"         "what would          change the          ├─ passed → status "verified",
   + evidence           change?"            cells, log them      │           hypothesis "repaired"
                        + warnings                               └─ failed → fix it or roll back
                        + predicted verdict
```

### The repair language (a `RepairPlan`, in [tools/repair.py](../tools/repair.py))

The LLM doesn't write code. It fills in a form (`RepairPlan`) containing:

- `hypothesis_id`, the hypothesis this repair belongs to (it must exist);
- `operations`, chosen from only 4 kinds:
  - `map_values`: replace exact values, `{"Birmingam": "Birmingham"}`;
  - `transform`: strip, lower, upper, title, collapse whitespace, remove characters, regex replace;
  - `fill_from_dependency`: set a cell to the **clear majority** of its group (for example, every row with the same
    zip should share one city). The majority must be at least 60% and the group at least 3 rows. The model
    can raise these limits but **not lower them**;
  - `set_value`: one constant, only on selected rows. It refuses to overwrite a whole column;
- `postconditions`, what must be true afterwards: a dependency holds, values match a regex, or some values are gone.

**Why a form instead of code:** we can check it, preview it, verify it and undo it. With generated code we could
do none of that, and running it would be unsafe.

### `preview_repair`: look before you change

It computes the exact list of cell changes (`row_id, column, old, new`) **without applying them**, then returns:

- how many cells and rows would change, and the most common old → new transitions;
- **warnings**, such as:
  - more than 20% of a column would change;
  - the plan is identical to one that already failed;
  - a large block of rows (10 or more, at least 20% of a group) would be overwritten by a value that looks
    nothing like theirs, which means they are probably not typos;
  - the mapping is ambiguous;
- **`predicted_verification`**: the verdict that verification *would* give, computed in advance.

**Why:** the agent can catch a bad plan for free, before it touches the data.

### `apply_repair`: change, log, verify

- It refuses if the data changed since the preview (`data_version`).
- It writes the new values and records an `Operation` in the log.
- It **verifies automatically**. The model cannot skip this, because it happens in Python inside the same call.
- It re-checks earlier failed repairs, because a new repair may have fixed them.

### `rollback_repair`: undo

It puts the old values back. It refuses if a later repair changed the same cells (roll back the later one first).

---

## 4. Verification: how we decide a repair is good ([tools/verify.py](../tools/verify.py))

`run_verification()` runs 5 checks. **All** must pass:

| # | Check | The question it answers |
|---|---|---|
| 1 | Changes present | Are all the logged changes really in the table? |
| 2 | No unexplained changes | Is every changed cell in the table explained by some logged repair? |
| 3 | Postconditions | Are the model's own conditions true **after** the repair? (Before vs after is reported.) |
| 4 | **Collateral check** | Did a *different* strong relationship in the data (confidence ≥ 0.95) get clearly worse? |
| 5 | **Format check** | Did the repair rewrite most values of a format that is common in the column? |

Checks 1–3 test what the model **claims**. Checks 4–5 are **independent**: the model doesn't choose them.

**Why checks 4 and 5 exist (each one comes from a real failure):**

- **Collateral (soccer):** one repair made its own check better (15 → 3 bad groups) but would have damaged
  704 correct cells. Lesson: a repair can "pass its own test" and still be wrong, so we also check relationships
  the model didn't pick.
- **Format (tax):** the model "knew" US zip codes have 5 digits and padded about 1,500 values, which were correct
  in this dataset. Lesson: the model trusts outside knowledge over the data, so a format shared by many rows is
  protected. The rule is that a format used by at least 5% of a column can't have half or more of its values
  rewritten (when 20 or more cells are involved).

If verification fails, the result says why and what to do next (fix it with another repair, or roll back).
If it passes, the hypothesis is marked `repaired` automatically, which saves a turn.

---

## 5. The safety nets that end the session

- **`finish` can be refused** ([agent/meta_tools.py](../agent/meta_tools.py)) while any repair is unverified or
  failed, or while any hypothesis is still `open`. The agent has to tidy up before it can stop.
- **`rollback_unverified()`** runs in the loop's `finally:` block. Any repair still unverified at the end is
  undone. So **only verified changes reach `repaired.csv`**, even if the run crashes or hits 60 turns.
- **`flag_for_human`**: when the agent finds a problem it can't fix safely, it reports the rows instead of guessing.
  Rows can be selected with filters (for example, "Score matches this regex"). Flags are scored separately.

**Why:** we want the agent to prefer "no change" over "wrong change". A damaged correct cell is worse than a
missed error, because nobody goes looking for it.

---

## 6. The LLM client ([agent/llm.py](../agent/llm.py))

- It talks to any OpenAI-compatible API (OpenRouter by default). The model and key come from `.env`.
- It retries on rate limits, but never sends more than `max_requests`.
- Reasoning: set `DQ_LLM_REASONING=low|medium|high`. The model's reasoning is sent back to it on later turns
  (the loop keeps the last 3), so it keeps its train of thought.
- It counts tokens, including reasoning tokens, into `run_info.json`.

---

## 7. The two baselines: what we compare against

| | Fixed pipeline ([baselines/fixed_pipeline.py](../baselines/fixed_pipeline.py)) | One-shot LLM ([baselines/one_shot_llm.py](../baselines/one_shot_llm.py)) | Agent |
|---|---|---|---|
| Who decides | fixed rules | LLM, once | LLM, step by step |
| Looks at data | profile + all dependencies ≥ 0.9 | one precomputed profile | as much as it wants (60 turns) |
| Verification | none | none | 5 checks, automatic |
| Can undo | no | no | yes |

All three use the same repair executor (`compute_changes`), so the differences come only from the decisions.

---

## 8. Evaluation ([evaluation/evaluate.py](../evaluation/evaluate.py))

It compares dirty, repaired and ground truth cell by cell:

- **error cells**: dirty ≠ truth;
- **changed cells**: repaired ≠ dirty;
- **precision**: of the changed cells, how many now equal the truth;
- **recall**: of the error cells, how many were fixed;
- **F1**: a balance of precision and recall;
- **damaged correct cells**: cells that were right and are now wrong. This is the number we care most about;
- **flag precision**: of the flagged cells, how many were real errors.

Each run writes `runs/<method>/<dataset>/`: `repaired.csv`, `metrics.json`, `run_info.json`, plus `trace.jsonl`
(every turn and tool call) and `report.md` for the agent.

---

## 9. The design rules in one list

| Rule | How the code enforces it |
|---|---|
| Ground truth never visible | `run.py` loads it only after cleaning is finished |
| No LLM-generated code | the model fills in a `RepairPlan` form with 4 operation kinds; Python executes it |
| No hardcoding | the tools are generic, and the prompt contains no dataset names, columns or recipes |
| Max 60 requests | `max_steps=60` and `llm.max_requests = max_steps` |
| No silent damage | preview → apply → automatic verification → rollback; unverified changes are undone at the end |
| Explainable | every changed cell is in the log with its hypothesis and evidence; `trace.jsonl` records every turn |

---

## 10. Where to look first

1. [run.py](../run.py): the whole run in 80 lines.
2. [agent/loop.py](../agent/loop.py) `run_agent`: the loop.
3. [tools/repair.py](../tools/repair.py) `preview_repair` / `apply_repair`: the repair lifecycle.
4. [tools/verify.py](../tools/verify.py) `run_verification`: the 5 checks.
5. [agent/prompts.py](../agent/prompts.py): what the model is told.
6. Any `runs/agent/<dataset>/trace.jsonl`: see a real run, turn by turn.
