# Building an Autonomous Data-Quality Agent — Short Version

A condensed version of [BUILD_BOOK.md](BUILD_BOOK.md). Same structure, fewer details. Read the full book when you need the reasoning behind a choice.

---

## 1. The problem

Real tables contain errors:

- typos (`birmingxam`);
- mixed formats (`7:10aDec 1` versus `07:10 AM`);
- placeholders meaning "missing" (`empty`);
- contradictions (one hospital with two phone numbers).

Cleaning means **finding and fixing** these errors **without damaging correct cells**.

There are two classic approaches, and both have a weakness:

- **A fixed rule pipeline** applies every rule everywhere, even where the rule is wrong.
- **One LLM call** cannot look again, test an idea, or check its own work.

An **agent** works like a careful analyst: *investigate → hypothesis → evidence → repair → verify → report*. The LLM decides what to do next; Python does all the computing.

The agent knows nothing in advance: no column meanings, no dataset name, no cleaning rules, no access to the correct answers. Everything has to be discovered from the data. That is why the rule is **no hardcoding**.

**The benchmark.** Six UniClean datasets (hospital, flights, beers, rayyan, tax, soccer). Each has a dirty file and a clean file, aligned row by row. Everything is measured **cell by cell**.

**The core concept: functional dependencies (FDs).** `A → B` means "rows with the same A should have the same B". For example, `ZipCode → City`, or `flight → scheduled departure time`. In dirty data these hold approximately (say 97% of rows), and the rows that break them are where the errors are. If 17 rows of a hospital say `birmingham` and 1 says `birmingxam`, the majority is evidence.

> **Key idea.** Errors are rare values that break patterns. The majority within a dependency group is evidence.

---

## 2. Five design rules

| Rule | Why |
|---|---|
| **The LLM decides, Python computes** | LLMs count badly but choose well; Python is exact and repeatable |
| **No execution of LLM-generated code**: repairs use a closed JSON "repair language" | Safe, auditable, can be undone, can't crash the run |
| **No hardcoding** of datasets, columns or recipes | Otherwise we would measure tuning, not cleaning |
| **The ground truth is never visible** | It is loaded only after the run, for scoring |
| **Changing a correct value is the worst outcome** | When unsure, abstain or flag for a human |

---

## 3. Architecture

```
LLM  ⇄  agent loop (budget, clock, trimming, safety net)
            ⇣ execute(name, args)
        tool registry (validates, clamps, never raises, caps output)
            ⇣
  investigate │ repair (preview/apply/rollback) │ verify │ notebook (hypotheses, flags, finish)
            ⇣
        ToolContext: working df · original df · repair log · data_version · cache

After the run: run.py → evaluation (ground truth enters only here)
```

| Folder | Role |
|---|---|
| [tools/](../tools/) | Everything that touches data |
| [agent/](../agent/) | Loop, LLM client, prompts, notebook, report |
| [evaluation/](../evaluation/) | Metrics, used after the run |
| [baselines/](../baselines/) | Fixed pipeline and one-shot LLM |
| [tests/](../tests/) | Offline tests with a fake LLM |

---

## 4. The layers

### 4.1 Data and context

- Data is loaded **as strings** (`dtype=str, keep_default_na=False`). Otherwise pandas turns `00501` into `501` and `"NA"` into NaN; whether `empty` means "missing" is for the agent to discover.
- [tools/context.py](../tools/context.py) holds the working copy, the original, the change log, and a `data_version` counter (incremented on every change) so a stale preview cannot be applied.

### 4.2 Tools are contracts

A tool is a **Pydantic model** (arguments plus limits) and a **function** `f(ctx, args) -> dict`. The model becomes the JSON schema the LLM sees.

The **registry** ([tools/registry.py](../tools/registry.py)):

- validates every call;
- clamps small mistakes (`limit: 200` becomes 100, with a note) instead of failing;
- **never raises**: errors come back as `{"error": ...}`, so the agent can correct itself;
- caps results at 6,000 characters.

There are 16 tools: 7 to investigate, 4 to repair, 5 for the notebook.

### 4.3 Investigation: how the agent "sees"

The agent never sees the whole table, only **summaries computed over all rows**. A sample would hide rare errors; frequency counts expose them.

- **Profiling.** Per-column statistics, values recurring across columns (likely placeholders), and **shapes**: `07:10 AM` becomes `99:99 AA`, so format variants stand out.
- **Exploring.** Distinct values sorted rarest first. Row queries use structured filters (`eq`, `in`, `regex`, ...), never code.
- **Dependencies.**
  - `find_dependencies` tests A → B. Confidence is the share of rows agreeing with their group's majority.
  - Key-like columns are skipped (an ID "determines" everything and tells us nothing), and so are weakly supported patterns.
  - `check_dependency` shows the violating groups: the majority, the minority values, and **how similar each minority is to the majority**.
  - A similar minority (`birmingxam`, similarity 0.9) is likely a typo. A very different one (`Solna` versus `Hamburg`) suggests the rule may not be real.
- **Similar values.** A fast TF-IDF pre-filter, then exact string similarity, with context columns so `Paris, TX` is not confused with `Paris, France`.

### 4.4 The repair language

A repair is a **plan**: a hypothesis id, a rationale, operations and postconditions ([tools/repair.py](../tools/repair.py)).

- **Operations:**
  - `map_values` (an explicit `{old: new}` mapping);
  - `transform` (strip, case, regex replace, ...);
  - `fill_from_dependency` (the group majority);
  - `set_value` (a constant on selected rows only).
- **Postconditions:**
  - `dependency_holds`;
  - `matches_regex`;
  - `values_absent`.
- **Enforced in code:** each plan needs a recorded hypothesis, the postconditions must cover every repaired column, and rows are never deleted.

**The majority rule** (`fill_from_dependency`): the winner must be unique, the group must have at least 3 voters, and the winner must hold at least 60% of them. Otherwise the group is skipped; no guessing. Placeholder values like `empty` **do not vote, but can be filled**. Getting this wrong at first blocked about half of the flights errors.

**The lifecycle:**

1. **Preview**: changes computed on a copy. You get the top transitions, warnings, and the predicted verification verdict.
2. **Apply**: refused if the data changed since the preview; then verified automatically.
3. **Rollback**: undoes a repair if needed.

The preview warns about:

- very large changes;
- a plan identical to one that already failed;
- **ambiguous mappings**: `x5%` could be `95%`, `85%` or `75%`.

### 4.5 Verification: the safety net

This is the most important part. There are four checks, computed by Python, never by the LLM ([tools/verify.py](../tools/verify.py)):

1. the logged changes are really in the data;
2. there are no unexplained changes;
3. the postconditions are checked before and after; a postcondition that already held before is flagged as proving nothing;
4. **the collateral check**: strong relationships in the original data (confidence ≥ 0.95) must not get clearly worse. The tolerance is max(2 rows, 20% of the cells changed).

**Why check 4 exists: the agent writes its own exam.** In one run, the agent filled `Stateavg` from `Condition + MeasureCode`. Its own postcondition (`Condition + MeasureCode → Stateavg` holds) passed by construction, yet the repair damaged 20 correct cells. The collateral check caught it: `Stateavg → State` went from 22 to 44 inconsistent rows. Good repairs make such relationships worse by 0 to 3 rows at most.

**The biggest lesson: "the check improved" does not mean "the repair was safe".**

| Repair | Its own check | Reality |
|---|---|---|
| Hospital, 10 columns | Failed (one 2-row group left) | 299 / 299 correct |
| Soccer, city from team | Failed, but improved 15 → 3 | 704 correct cells damaged |

So verification **stays strict**. Instead of relaxing it, we made recovery automatic: after each apply, earlier failed repairs are **re-checked**, and the 299-cell repair passes once its leftovers are fixed.

**The end-of-session safety net:** whenever and however the run ends, every unverified repair is **rolled back**. Only verified changes reach the output.

### 4.6 The agent loop

[agent/loop.py](../agent/loop.py) is deliberately small and contains **no cleaning logic**. It adds:

- a **60-turn budget**, with a warning 3 turns before the end;
- a **turn clock** ("12 of 60 used"), placed as the first key of a result so it survives truncation;
- **context trimming**: the last 8 results are kept in full, older ones shortened;
- **error handling**: bad tool calls and provider failures are handled without crashing;
- the **final rollback**;
- a full trace of the run in `trace.jsonl`.

The **notebook tools**:

- hypotheses (H1, H2, ...);
- `flag_for_human`, which is how the agent abstains;
- `finish`, which is **refused** while a repair is unverified or a hypothesis is still open.

### 4.7 LLM client and prompt

- **Client** ([agent/llm.py](../agent/llm.py)):
  - works with any OpenAI-compatible provider, configured with `DQ_LLM_*` environment variables;
  - handles rate limits, retries and bad tool calls;
  - has a **hard request cap** (60 per run, retries included);
  - uses **temperature 0** for repeatable runs.

  It uses no LangChain: the loop is about 100 lines, and every part of it needs to be visible.
- **Prompt** ([agent/prompts.py](../agent/prompts.py)): **principles, not steps**. A step-by-step recipe would be hardcoding in disguise. Examples:
  - "never guess, but a majority within a dependency is evidence";
  - "check how missing values are encoded";
  - "similar-looking is not the same".

  **Lesson:** prompt wording helped little. Structural changes helped a lot: batching, auto-verification, clamping, prediction.

---

## 5. Measuring it

Let E be the error cells (dirty ≠ clean) and C the changed cells.

| Metric | Meaning |
|---|---|
| Repair precision | Share of my changes that are now correct |
| Repair recall | Share of all errors I fixed |
| F1 | Balance of the two |
| **Damaged cells** | Correct cells I broke. Always report this next to F1 |
| Abstention | Flagged cells, and how many of them were real errors |

**Baselines:**

- **Fixed pipeline**: the same tools, no LLM, every rule applied everywhere. The difference with the agent measures the value of **judgement**.
- **One-shot LLM**: the same model and repair language, one answer. The difference with the agent measures the value of **iteration**.

**Protocol:**

- **Development datasets:** hospital, flights, tax, soccer. We looked at their answers, so their scores are slightly flattering.
- **Held-out datasets:** beers and rayyan are run once, **after the code is frozen**.
- Results are reported separately for the two groups.

---

## 6. What happened

| Round | Hospital | Soccer | Tax | Flights |
|---|---|---|---|---|
| 1 | 0.10 | – | – | – |
| 2 | 0.48 | – | – | – |
| 3 | **0.86** (0 damaged) | 0.26 | 0.04 | 0.00 |
| 4 | 0.39 | 0.25 | 0.00 | 0.02 |
| Fixed baseline | 0.88 (70 damaged) | 0.39 (90 damaged) | 0.22 (27 damaged) | 0.34 (199 damaged) |

**The main bugs and their lessons:**

| Problem | Fix | Lesson |
|---|---|---|
| Profiling one column per turn | 6 columns per call | Batch inside the tool |
| "9 violations" but not which | Show examples | Errors must be diagnosable |
| Placeholders could not be filled | Placeholders don't vote, but can be repaired | Tool semantics can silently block good repairs |
| 299 correct cells rolled back | Automatic re-check | Make recovery automatic |
| A bad repair passed its own check | Collateral check | Never let the agent grade itself |
| The same failing plan, 3 times | Identical-plan warning and prediction | Cheap guards save turns |

**Verification correctly blocked:**

- soccer "one city per team" (704 cells would have been damaged);
- a tax repair aimed at the wrong column;
- two flawed flights plans.

**Lessons:**

1. Safety and coverage pull in opposite directions. The agent's precision is near 1.0; its weakness is recall.
2. Good feedback makes a good agent.
3. Structure beats prompting.
4. The free model and the 60-turn budget are the ceiling.
5. Single runs are noisy.

---

## 7. Explaining it

**The 30-second pitch.**

> "An autonomous agent that cleans tables it has never seen. An LLM investigates with tools, states hypotheses and proposes repairs, but never touches the data or writes code. Repairs are typed plans that Python previews, applies, verifies independently and rolls back if they fail. It is very precise and damages almost no correct cells, while a rule pipeline with similar recall damages dozens. Its weakness is coverage, limited by the model and the turn budget."

**A worked example (hospital):**

1. **Profile:** `State` has 954 × `al`, 20 × `ak`, 16 × `xl`, 10 × `ax`.
2. **Hypothesis H1:** `xl` and `ax` are corrupted `al`.
3. **Evidence:** those rows have Alabama cities, and the `ProviderNumber` groups have a clear `al` majority.
4. **Plan:** fill `State` from `ProviderNumber`; postcondition: `xl` and `ax` are absent.
5. **Preview:** 26 changes, predicted to pass.
6. **Apply:** verified; H1 marked repaired.
7. **Score:** 26 / 26 correct, 0 damaged.

**Likely questions:**

- *Why not let it write code?* A closed language is safe, logged, previewable and undoable; generated code can do anything.
- *How do you know it isn't cheating?* The ground truth is loaded only after the run, there are no names in the code, and two datasets are held out.
- *Why is recall low?* By design it abstains when evidence is ambiguous, and it has a 60-turn budget. The baseline's recall comes with damage.
- *Isn't the LLM grading itself?* No. Python verifies, and the collateral check uses relationships the agent did not choose.
- *Why an agent rather than better rules?* Rules apply everywhere, including where they are wrong (704 cells on soccer). The agent can reject a pattern and abstain.

---

## 8. Rebuild it: milestones

Each milestone can be tested without an LLM.

1. **Data and evaluation.** Test: `evaluate(dirty, dirty)` gives 0 damaged; `evaluate(dirty, clean)` gives recall 1.0.
2. **Context and registry.** Test: bad arguments return `{"error": ...}` instead of crashing.
3. **Read-only tools.** Test: on hospital, `birmingxam` shows up as a similar minority value.
4. **The repair language, preview, apply and rollback.** Test: apply then roll back, and the table equals the original.
5. **Verification, collateral check, re-check, final rollback.** Test: [tests/test_verification.py](../tests/test_verification.py).
6. **Fixed baseline.** Test: it runs on all six datasets, giving you a number to beat.
7. **LLM client.** Test: `python scripts/check_llm.py`.
8. **Loop with a fake LLM.** Test: [tests/test_loop_plumbing.py](../tests/test_loop_plumbing.py).
9. **Prompt and real runs.** Read every trace, and fix tools rather than prompts.
10. **Freeze, run everything once,** and report development and held-out results separately.

**Limitations:**

- results depend on the model;
- a 60-turn budget;
- single runs;
- thresholds tuned on development data;
- the collateral check needs a strong relationship involving the repaired column;
- no world knowledge.

**Next steps:**

- auto-fix over-escaped regexes;
- a halfway checkpoint message;
- a stronger model;
- several runs per dataset.

**Commands:**

```
python run.py --method fixed    --dataset all
python run.py --method one_shot --dataset all
python run.py --method agent    --dataset hospital
```
