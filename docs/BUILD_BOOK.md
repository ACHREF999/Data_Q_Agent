# Building an Autonomous Data-Quality Agent

### A practical book: how it works, why it is built this way, and how to rebuild and explain it

---

## How to read this

The book follows the order in which you would build the system yourself:

- **Part I**: the problem.
- **Part II**: the design decisions.
- **Part III**: each layer of code, one chapter at a time.
- **Part IV**: how we measure it.
- **Part V**: what happened when we ran it, including what went wrong.
- **Part VI**: how to explain it and how to rebuild it from scratch.

Every chapter ends with a **"Key idea"** box. If you only read those boxes you will still be able to explain the system. File links point to the real code (for example [tools/repair.py](../tools/repair.py)), so you can open the code while you read.

---

# Part I — The problem

## Chapter 1. What we are building

### 1.1 Data cleaning in one paragraph

Real tables contain mistakes:

- typos (`birmingxam` instead of `birmingham`);
- inconsistent formats (`7:10aDec 1` versus `07:10 AM`);
- placeholders for missing values (`empty`, `N/A`);
- contradictions (two rows for the same hospital with different phone numbers);
- conflicting reports from several sources (three websites giving three departure times for one flight).

Data cleaning means *detecting* these errors and *repairing* them, without damaging the cells that were already correct.

### 1.2 Why an "agent"?

There are two classic approaches.

1. **A fixed pipeline.** A human writes rules such as "for every dependency, take the majority". It is fast and predictable. But it is blind: it applies every rule everywhere, including where the rule is wrong.
2. **Ask an LLM once.** You give the model a summary of the table and ask "what should be fixed?". It can use world knowledge, but it cannot look again, cannot test an idea, and cannot check its own work.

An **agent** sits in between. It works the way a careful human analyst does:

> investigate → form a hypothesis → look for evidence → repair → verify → report

The LLM is the "analyst brain" that decides what to look at and what to do next. Python does all the actual computation.

### 1.3 What "autonomous" means here

The agent gets a table it has never seen. It is given:

- no column meanings;
- no cleaning rules;
- no dataset name;
- no access to the correct answers.

It must discover everything from the data itself. That is why the project has a strict **no hardcoding** rule: nothing in the agent may mention a specific dataset, column or cleaning recipe.

> **Key idea.** The agent is an LLM that *decides* (what to investigate, what to repair, when to stop) on top of Python tools that *compute*. It must work on any table, without being told what the table is.

---

## Chapter 2. The data and the benchmark

### 2.1 UniClean

We use six datasets from the UniClean benchmark. Each one comes as a **dirty** file and a **clean** (ground truth) file. The two files are aligned row by row through an `index` column.

| Dataset | Rows | Error cells | Main error types |
|---|---|---|---|
| hospital | 1,000 | 509 | Letters replaced by `x` (`birmingxam`) |
| flights | 2,376 | 4,920 | Many sources disagree about times; missing values; mixed formats |
| beers | 2,410 | 3,358 | Formats, units, missing values |
| rayyan | 1,000 | 993 | Bibliographic fields, formats |
| tax | 10,000 (subset) | 375 | Doubled quotes, wrong state, wrong zip, wrong flag |
| soccer | 10,000 (subset) | 1,527 | Swapped surnames, wrong city (`Solna` injected), corrupted seasons |

[scripts/download_data.py](../scripts/download_data.py) downloads the files and aligns them into `data/dirty/` and `data/ground_truth/`.

### 2.2 A cell is the unit of everything

We compare tables **cell by cell**:

- an **error cell** is a cell where the dirty value differs from the clean value;
- a **changed cell** is a cell the method modified;
- a **correct repair** is a changed cell whose new value equals the clean value;
- a **damaged cell** is a cell that was correct and that the method changed. This is the worst outcome.

### 2.3 The most important concept: functional dependencies

A **functional dependency (FD)** `A → B` means: *rows with the same A should have the same B*.

- `ZipCode → City`: one zip code belongs to one city.
- `ProviderNumber → PhoneNumber`: one hospital has one phone number.
- `flight → sched_dep_time`: one flight has one scheduled departure time, whichever website reports it.

In dirty data, FDs are **approximate**: they hold for 97% of rows and are broken by the other 3%. That 3% is where the errors are. If 17 rows of a hospital say `birmingham` and 1 row says `birmingxam`, the majority is almost certainly right.

Most of this project is built around that idea. But dependencies can also mislead you, and the system needs ways to notice when they do (Chapter 9).

> **Key idea.** Errors show up as *rare values that break patterns*. The strongest patterns are dependencies between columns (A → B). The majority within a group is evidence; a rare value that disagrees is suspicious.

---

# Part II — Design

## Chapter 3. The five principles

Each rule exists because something goes wrong without it.

### Principle 1: the LLM decides, Python computes

The LLM never touches the data directly. It calls **tools** (Python functions) and reads their results. Counting, grouping, comparing and changing cells is always done by Python.

*Why:* LLMs are bad at counting 10,000 rows and very good at deciding *what is worth counting*. Python is also exact and repeatable.

### Principle 2: no execution of LLM-generated code

The agent cannot write pandas code. A repair is described in a small **repair language** (a JSON structure with a fixed set of operation types), which Python validates and then executes.

*Why:*

- **safety**: generated code could delete files or rows;
- **auditability**: every change is a logged, typed operation;
- **reliability**: a typo in generated code would crash the run.

### Principle 3: no hardcoding

There are no dataset names, column names or cleaning recipes in the agent.

*Why:* otherwise we would be measuring how well we tuned it to these six datasets, not how well it cleans unknown data.

### Principle 4: the ground truth is never visible

The clean files are loaded **only after** cleaning has finished, in [run.py](../run.py), to compute the metrics. The agent cannot import the evaluation module.

*Why:* otherwise the results are meaningless.

### Principle 5: changing a correct value is the worst outcome

When the evidence is ambiguous, the agent should **abstain** (do nothing) or **flag for a human**, rather than guess.

*Why:* a cleaning tool that damages good data is worse than no tool at all. A user can live with errors the tool missed (low recall). They cannot trust a tool that introduces new errors (low precision).

> **Key idea.** Decide versus compute. A closed repair language instead of code. No hardcoding. No peeking at the answers. Never damage correct data.

---

## Chapter 4. The architecture

```
                         ┌──────────────────────────────┐
                         │   LLM (any OpenAI-compatible │
                         │   provider: OpenRouter, ...) │
                         └──────────────┬───────────────┘
                     tool calls (JSON)  │  ▲  tool results (JSON, capped)
                                        ▼  │
┌────────────────────────────────────────────────────────────────────┐
│  AGENT LOOP  (agent/loop.py)                                       │
│  turn budget · turn clock · context trimming · safety net at end   │
└──────────────┬─────────────────────────────────────────────────────┘
               │ execute(name, args)
┌──────────────▼─────────────────────────────────────────────────────┐
│  TOOL REGISTRY  (tools/registry.py)                                │
│  validates arguments (Pydantic) · clamps limits · never raises     │
└──────┬───────────────┬──────────────────┬──────────────────────────┘
       │               │                  │
┌──────▼──────┐ ┌──────▼────────┐ ┌───────▼─────────────┐ ┌──────────────┐
│ INVESTIGATE │ │ REPAIR        │ │ VERIFY              │ │ META-TOOLS   │
│ profiling   │ │ preview       │ │ postconditions      │ │ hypotheses   │
│ explore     │ │ apply         │ │ collateral check    │ │ flags        │
│ dependencies│ │ rollback      │ │ prediction          │ │ notebook     │
│ similarity  │ │               │ │                     │ │ finish       │
└──────┬──────┘ └──────┬────────┘ └───────┬─────────────┘ └──────────────┘
       └───────────────┴──────────────────┘
                       │
              ┌────────▼─────────┐
              │  ToolContext     │   df (working copy) · original · repair log
              │  (tools/context) │   data_version · cache
              └──────────────────┘

  After the run:  run.py → evaluation/evaluate.py (ground truth enters HERE only)
  Baselines:      baselines/fixed_pipeline.py · baselines/one_shot_llm.py
```

### File map

| Folder | Role |
|---|---|
| [tools/](../tools/) | Everything that touches data: the tools and the registry |
| [agent/](../agent/) | The loop, the LLM client, prompts, agent state, meta-tools, report |
| [evaluation/](../evaluation/) | Cell-level metrics (only used after a run) |
| [baselines/](../baselines/) | Fixed pipeline and one-shot LLM, for comparison |
| [scripts/](../scripts/) | Data download, LLM connection check |
| [tests/](../tests/) | Offline tests (a scripted fake LLM; verification cases) |
| [run.py](../run.py) | Entry point: run a method on a dataset, then evaluate |

> **Key idea.** Layers with one job each. The LLM only sees the registry. The registry only exposes validated tools. Tools only modify data through the logged repair lifecycle. Evaluation happens outside, afterwards.

---

# Part III — Building it, layer by layer

## Chapter 5. Data and the execution context

### 5.1 Load everything as strings

In [tools/data.py](../tools/data.py):

```python
df = pd.read_csv(path, dtype=str, keep_default_na=False)
df = df.set_index("index")          # becomes the row_id
```

- **`dtype=str`**: if pandas guesses types, `00501` (a zip code) becomes the number `501` and the leading zeros are lost. A tool that changes values just by loading them cannot be evaluated cell by cell.
- **`keep_default_na=False`**: otherwise pandas silently turns `"NA"`, `""` and `"null"` into NaN. Whether `"empty"` is a placeholder is something the *agent* must discover, not something the loader decides.

### 5.2 The ToolContext

[tools/context.py](../tools/context.py) holds everything the tools work on:

| Field | Meaning |
|---|---|
| `df` | The working copy that repairs modify |
| `original` | The untouched dirty data (for diffs, verification, rollback) |
| `previews` | Repairs computed but not yet applied |
| `operations` | The repair log: which cell changed, from what, to what, and why |
| `data_version` | Incremented on every change, so a stale preview cannot be applied |
| `agent_state` | Hypotheses, flags, turn count (set only when the agent runs) |
| `verify_repairs` | Verification on or off (the fixed baseline turns it off) |
| `cache` | Per-session computations (for example, the reference dependencies) |

> **Key idea.** Strings only, nothing guessed by the loader. One context object holds the working data, the original, and a full log of every change.

---

## Chapter 6. Tools as contracts

### 6.1 What a tool is

A tool is two things:

1. a **Pydantic model**, which describes the arguments and their limits (the contract);
2. a **Python function** `f(ctx, args) -> dict`.

```python
class QueryRowsArgs(BaseModel):
    conditions: list[RowCondition] = Field(default_factory=list)
    columns: list[str] | None = None
    offset: int = Field(0, ge=0)
    limit: int = Field(20, ge=1, le=100)      # the contract: at most 100 rows
```

Pydantic turns this model into a **JSON schema**. That schema is what the LLM sees as the tool's definition, so the same object both *describes* the tool to the LLM and *validates* what the LLM sends back.

### 6.2 The registry

[tools/registry.py](../tools/registry.py) is the only door between the LLM and the data. `execute()`:

1. finds the tool by name;
2. parses the JSON arguments;
3. validates them with Pydantic;
4. if a number or list is just over its limit (for example `limit: 200` when the maximum is 100), **clamps** it and adds a note instead of failing. This saves a whole turn;
5. runs the function;
6. **never raises**: any problem comes back as `{"error": "..."}`, so the agent can correct itself instead of the run crashing.

Two more details matter in practice:

- **Results are capped at 6,000 characters.** Long results are cut, so tools that can produce a lot (profiles, dependency checks) shrink their own output to fit, and put the most important keys first.
- **Schemas are made portable.** Some providers reject `$ref` or `anyOf: [X, null]` in schemas. `_inline_schema` rewrites them so any OpenAI-compatible provider accepts them.

### 6.3 The tool list (16 tools)

| Group | Tools |
|---|---|
| Investigate | `profile_dataset`, `profile_column`, `get_distinct_values`, `query_rows`, `find_dependencies`, `check_dependency`, `find_similar_values` |
| Repair | `preview_repair`, `apply_repair`, `rollback_repair`, `verify_repair` |
| Meta (the agent's notebook) | `record_hypothesis`, `update_hypothesis`, `flag_for_human`, `get_notebook`, `finish` |

> **Key idea.** Each tool is a contract (Pydantic model → JSON schema) plus a function. The registry validates, clamps small mistakes, and turns every failure into a message the agent can react to.

---

## Chapter 7. Investigation tools: how the agent "sees"

The agent never sees the full table. It sees **summaries computed over all rows**, paginated. This matters: a sample of 20 rows would hide a rare error, but a frequency count over all rows exposes it.

### 7.1 Profiling ([tools/profiling.py](../tools/profiling.py))

- **`profile_dataset`**: one line per column (distinct count, most frequent value and its share, share of numeric values), plus a few sample rows. It also lists **values that recur across several columns**, such as `empty` appearing as a frequent value in 10 columns. Those are probably missing-value placeholders. The tool reports this; the agent judges.
- **`profile_column`** (up to 6 columns per call): top values, singleton values, lengths, numeric summary, whitespace and case variants, and **value shapes**.

**Shapes** abstract each value into a pattern: `A` = uppercase, `a` = lowercase, `9` = digit, other characters kept as they are.

```
'07:10 AM'    → '99:99 AA'
'7:10aDec 1'  → '9:99aAaa 9'
```

If 95% of a column has shape `99:99 AA`, the other shapes are format variants, found without knowing what the column means.

### 7.2 Exploring ([tools/explore.py](../tools/explore.py), [tools/conditions.py](../tools/conditions.py))

- **`get_distinct_values`**: the values of a column with their counts. It can sort by **ascending** frequency, which is very useful because errors are usually rare.
- **`query_rows`**: rows matching structured filters, written as `RowCondition(column, op, value)` with `op` one of `eq`, `ne`, `in`, `not_in`, `contains`, `regex` or `not_regex`. The LLM never writes pandas filter code. `row_id` can be used as a column name.

### 7.3 Dependencies ([tools/dependencies.py](../tools/dependencies.py))

**`find_dependencies`** tests every pair "column A → column B" (and optionally pairs of columns on the left side).

```
for each lhs group (rows sharing the same A value) with at least 2 rows:
    count the most frequent B value in the group
confidence = (sum of those top counts) / (rows in groups of size ≥ 2)
```

Three refinements:

- **Key-like columns are skipped** (more than 95% distinct values). A unique ID trivially "determines" everything, which tells us nothing.
- **Support**: a dependency backed by only 5 rows is not trusted (`min_support_rows`).
- **Minimality**: if `A → C` already holds, `A + B → C` is not reported.

**`check_dependency`** (up to 6 right-hand columns per call) shows *where* a dependency breaks. For each violating group it gives:

- the majority value and its share;
- the minority values, each with its **similarity to the majority**;
- example row ids.

The similarity is the key piece of evidence:

- a minority value **similar** to the majority (`birmingxam` vs `birmingham`, similarity 0.9) looks like a typo, so repair it;
- a minority value **very different** from the majority (`Solna` vs `Hamburg`) may mean the dependency is not real, or that the error is on the other side (in A, not B). Be careful.

When placeholders are ignored, it also reports how many placeholder cells could be **filled** from a clear majority.

### 7.4 Similar values ([tools/similarity.py](../tools/similarity.py))

`find_similar_values` finds values that may mean the same thing, in two ways:

- **`normalized_key`**: identical after lowercasing and removing spaces and punctuation (`New York` = `new-york`);
- **`fuzzy`**: edit-similar values. Comparing every value with every other value is too slow (20,000 values means 200 million pairs), so it works in two steps. First, a fast filter: TF-IDF over character 2–3-grams, keeping pairs with cosine similarity ≥ 0.4. Second, an exact edit similarity (difflib) on those pairs only, ≥ `min_similarity`.

It can also show **context columns**, because similar-looking values are not always the same thing: `Paris, TX` is not `Paris, France`.

> **Key idea.** Investigation tools summarize *all* rows, so rare errors become visible. Dependencies and their majority-versus-minority groups are the strongest evidence. Similarity separates likely typos from genuine conflicts.

---

## Chapter 8. The repair language

### 8.1 A repair is a plan, not code

```json
{
  "hypothesis_id": "H2",
  "rationale": "City values with 'x' are typos of the majority city per hospital",
  "operations": [
    {"kind": "fill_from_dependency", "column": "City", "lhs": ["ProviderNumber"]}
  ],
  "postconditions": [
    {"kind": "dependency_holds", "lhs": ["ProviderNumber"], "rhs": "City"}
  ]
}
```

These are defined in [tools/repair.py](../tools/repair.py).

**Operation kinds** (a closed list):

| Kind | What it does |
|---|---|
| `map_values` | Explicit `{old: new}` mapping |
| `transform` | String transforms: strip, lower, upper, title, collapse whitespace, remove characters, regex replace |
| `fill_from_dependency` | Set the column to the clear majority of its lhs group |
| `set_value` | A constant on selected rows (must select rows; refuses to overwrite a whole column) |

**Postconditions** (what must be true afterwards):

| Kind | Meaning |
|---|---|
| `dependency_holds` | `lhs → rhs` has no violations (or at most `max_violations`) |
| `matches_regex` | The column fully matches a pattern |
| `values_absent` | These values no longer appear |

Each postcondition is checked either on the rows the repair touched (`scope = affected_rows`) or on the whole table (`all_rows`).

**Rules enforced by code, not just requested in the prompt:**

- every plan references a **recorded hypothesis**, so no repair happens without a stated reason;
- postconditions must **cover every repaired column**;
- at most 20 operations per plan;
- rows are never deleted; only cell values change.

### 8.2 The majority algorithm (`fill_from_dependency`)

```
voters  = rows whose lhs and column hold no ignored value
for each lhs group:
    winner = the most frequent value among voters, if
             - it is unique (no tie),
             - the group has ≥ min_group_size voters (default 3),
             - its share ≥ min_majority_share (default 0.6)
change every row of the group whose value ≠ winner
   (including cells holding an ignored value, e.g. "empty")
optional: only change values similar to the winner (min_similarity_to_majority)
```

Two details were learned the hard way:

- **Ignored values do not vote, but can still be repaired.** If `empty` counts as a vote, it can win and block the repair. If cells holding `empty` cannot be changed, missing values can never be filled. The first version did the latter, and that blocked about half of the flights errors (Chapter 15).
- **Ties and small groups are skipped on purpose.** A group of 2 rows with 2 different values has no majority. Guessing there would violate Principle 5.

### 8.3 The lifecycle: preview → apply → (verify) → rollback

```
preview_repair(plan)   compute the cell changes on a copy, show transitions,
                       warnings, and the PREDICTED verification verdict
apply_repair(preview)  refused if the data changed since the preview (data_version);
                       applies the changes, logs them, VERIFIES automatically,
                       re-checks earlier repairs that had failed
rollback_repair(op)    restores the old values (refused if a later repair
                       touched the same cells: undo that one first)
```

The preview shows the **top transitions** (for example `birmingxam → birmingham × 3`), so the agent can see exactly what will happen before committing.

Three kinds of warning protect against common mistakes:

- *"Changes more than 20% of a column."* That is large; make sure it is intended.
- *"Identical to op_X, which failed verification."* Repeating the same plan will fail again.
- *"Ambiguous mapping"*: `'x5%' → '95%'` gets flagged because `85%` and `75%` are just as similar. String similarity alone cannot decide, so the agent should use another column as evidence, or flag the case for a human.

> **Key idea.** Repairs are typed, validated plans tied to a hypothesis and to checkable postconditions. Nothing is applied without a preview on the current data. Every change is logged and can be undone.

---

## Chapter 9. Verification: the safety net

This chapter is the heart of the project's safety argument. Read it twice.

### 9.1 The four checks (computed by Python, never by the LLM)

[tools/verify.py](../tools/verify.py):

1. **Changes present**: every logged change is actually in the data.
2. **No unexplained changes**: every cell that differs from the original is explained by some active operation. Nothing was modified behind our back.
3. **Postconditions, before versus after.** For each postcondition we count violations before and after the repair. A postcondition that already held before is marked **vacuous**: it proves nothing.
4. **Collateral check**: strong relationships in the *original* data must not get clearly worse.

### 9.2 Why the collateral check exists: the agent writes its own exam

Postconditions are chosen by the agent. In practice, they often restate what the repair does. If you fill `Stateavg` from `Condition + MeasureCode`, then of course `Condition + MeasureCode → Stateavg` holds afterwards. That check can never fail.

**This happened in a real run.** That exact repair damaged 20 correct cells and passed its own postcondition. In reality, `Stateavg` depends on `State` (values look like `ak_scip-inf-3`), so the repair was overwriting Alaska values with Alabama ones.

The collateral check is a check **the agent does not choose**:

```
reference = strong dependencies of the ORIGINAL data
            (single-column lhs, confidence ≥ 0.95, support ≥ 20)
for each reference dependency that involves a repaired column:
    count inconsistent rows before and after this repair
          (rows disagreeing with their group's majority;
           empty cells and declared placeholders left out)
    FAIL if it got worse by more than max(2, 20% of the cells changed in those columns)
```

On the Stateavg repair: `Stateavg → State` went from 22 to 44 inconsistent rows, so the repair **fails**. On correct repairs (hospital, soccer season, tax state, flights times) the worsening is 0 to 3 rows, so they **pass**.

The tolerance exists because one row with two errors can legitimately make a relationship slightly worse once one of its errors is fixed.

Be honest about this check when you explain it:

- the 20% threshold was set from 8 examples on development data;
- it **cannot** catch a wrong repair when no strong relationship involves the repaired column (the soccer city case below). Another check caught that one.

### 9.3 "The check improved" does not mean "the repair was safe"

This is the most important lesson of the project. Two real repairs:

| Repair | Its own check | Reality |
|---|---|---|
| Hospital, 10 columns from ProviderNumber | Failed: one 2-row group left | **299 / 299 correct** |
| Soccer, city from team | Failed, but improved from 15 to 3 bad groups | **704 correct cells damaged** |

The soccer repair *improved* its check and was a disaster. In that dataset, teams genuinely play in several cities, so `team → city` is not a real rule. If we had relaxed verification to "passes if things got better", 704 cells would have been damaged.

**So verification stays strict.** What we fixed instead is **recovery**: when a later, corrective repair is applied, earlier failed repairs are **re-checked automatically**. The hospital repair passes once its two leftover rows are fixed, and all 299 cells are kept.

### 9.4 Prediction at preview time

The same checks run on the preview (on a copy), so the agent learns *before applying* that a plan would fail, and why: which postcondition, which relationship, example rows. This saves turns and lets the agent fix a plan without the apply-then-rollback round trip.

### 9.5 The end-of-session safety net

When the session ends, for whatever reason (finished, out of turns, provider error), **every repair that is not verified is rolled back** ([agent/loop.py](../agent/loop.py), `rollback_unverified`). Unverified changes never reach the output file. The report lists what was rolled back.

> **Key idea.** Verification is computed by Python and has four parts. The collateral check is the one the agent cannot game, because it uses relationships the agent did not choose. Strict verification plus automatic re-checking plus end-of-session rollback means only verified changes survive.

---

## Chapter 10. The agent loop

### 10.1 The loop is deliberately simple

[agent/loop.py](../agent/loop.py), simplified:

```python
messages = [system_prompt, task_message(n_rows, columns)]
for step in range(1, max_steps + 1):
    reply = llm.chat(trim_old_results(messages), tool_schemas)
    messages.append(reply)
    if no tool calls: nudge, and stop after 3 idle turns
    for call in reply.tool_calls:
        result = registry.execute(call.name, call.arguments, ctx)
        if it is the last call of the turn: result = {"turn": "12 of 60 used", **result}
        messages.append(tool_result(call.id, result))
    if agent_state.finished: break
finally:
    rollback_unverified(ctx)       # the safety net
```

There is **no pipeline** in the loop. The loop never decides what to investigate. That is the LLM's job. The loop only adds:

- **a turn budget** (60 by default), with a warning 3 turns before the end;
- **a turn clock**, added as the *first key* of the last result of each turn. The first key survives truncation, so the agent always knows how many turns it has used;
- **context trimming**: the 8 most recent tool results are kept in full; older ones are cut to 400 characters. Without this, the conversation grows until it exceeds the model's limits or becomes very expensive. The agent can call `get_notebook` to recover its state;
- **error handling**: a malformed tool call from the model is retried, then reported to the agent; a fatal provider error stops the run *cleanly*, so results are still saved;
- **a full trace** (`trace.jsonl`), which records every message and tool call, for analysis.

### 10.2 The agent's notebook (meta-tools)

[agent/meta_tools.py](../agent/meta_tools.py) and [agent/state.py](../agent/state.py):

- `record_hypothesis(statement, columns, evidence)` returns `H1`, `H2`, and so on.
- `update_hypothesis(id, status, evidence)` sets the status to supported, rejected, repaired or unresolved. **"Repaired" is only allowed after a verified repair**, and a passing verification marks it automatically.
- `flag_for_human(description, rows, reason)` is the abstention mechanism.
- `finish(summary)` is **refused** while a repair is unverified or a hypothesis is still open.

*Why hypotheses?* They force the agent to state *why* before acting. They give the report a reasoning trail. And they are enforced: there is no repair without a recorded hypothesis.

> **Key idea.** The loop is small and has no cleaning logic. Budget, clock, trimming, error handling and a final safety net. All intelligence is in the LLM's choices; all guarantees are in Python.

---

## Chapter 11. Talking to the LLM

[agent/llm.py](../agent/llm.py) contains a single client for **any OpenAI-compatible API** (OpenRouter, Groq, Gemini's compatible endpoint, OpenAI, local Ollama). It is configured with environment variables or a `.env` file:

```
DQ_LLM_BASE_URL=https://openrouter.ai/api/v1
DQ_LLM_API_KEY=...
DQ_LLM_MODEL=...
DQ_LLM_TEMPERATURE=0        # repeatable runs (default 0)
DQ_LLM_MIN_INTERVAL=13      # optional pause between calls (free tiers)
```

The engineering you need when using free tiers:

- **Rate limits (429):** wait as long as the provider asks, then retry. A *daily* quota is detected and stops the run cleanly.
- **Malformed tool calls** (the model produced invalid JSON): retried up to 3 times, then the agent is told.
- **Temporary server errors:** retried with increasing waits.
- **A hard request cap**: no more than `max_steps` requests per run, *retries included*.
- **Temperature 0**: makes runs more repeatable, so a before/after comparison means something. If a provider rejects the setting, the run continues without it.

*Why no LangChain or LangGraph?* The loop is about 100 lines. A framework would hide exactly the parts we need to control and explain: trimming, the clock, retries, the request cap and the safety net.

> **Key idea.** One provider-independent client. Robust to the realities of free APIs (rate limits, bad tool calls, server errors), with a hard request cap and temperature 0 for repeatability.

---

## Chapter 12. Prompt design

[agent/prompts.py](../agent/prompts.py)

The system prompt gives **principles, not steps**. It never says "first profile, then find dependencies, then...". It says how a careful analyst thinks:

- You only see the data through tools that summarize all rows; prefer summaries to reading rows one by one.
- Find out how missing values are encoded before reasoning about them.
- Work with explicit hypotheses; look for evidence that could *refute* them too.
- The strongest evidence: relationships between columns and frequencies (rare values that break a pattern).
- Similar-looking is not the same; check context.
- **Never guess.** A clear majority among rows that must agree (a dependency) is evidence, not a guess.
- Changing a correct value is the worst outcome; when in doubt, flag it for a human.
- A turn budget; act as soon as the evidence is sufficient; one plan can fix the same error in several columns.

**Why principles?** A step-by-step recipe would be hardcoding in disguise. It would also make the agent no better than the fixed pipeline.

**Lesson from the runs:** prompt nudges have limited power. The sentence "prefer summaries over reading rows one by one" did not stop the free model from reading rows for 50 turns on flights. Structural changes worked better than wording changes: batching (6 columns per call), automatic verification, clamping instead of errors, prediction in preview.

> **Key idea.** The prompt states principles. Hard guarantees live in code, because models follow structure more reliably than advice.

---

# Part IV — Measuring it

## Chapter 13. Evaluation

[evaluation/evaluate.py](../evaluation/evaluate.py). Let E be the error cells (dirty ≠ clean) and C the changed cells (repaired ≠ dirty).

| Metric | Formula | Question it answers |
|---|---|---|
| Repair precision | correct repairs / \|C\| | Of what I changed, how much is now right? |
| Repair recall | correct repairs / \|E\| | Of all errors, how many did I fix? |
| Repair F1 | 2PR / (P + R) | One number balancing both |
| Detection precision / recall | Same, but "changed an error cell" counts even if the new value is wrong | Did I at least find the errors? |
| Damaged correct cells | \|C \ E\| | **How many good cells did I break?** |
| Preservation | 1 − damaged / correct cells | Share of good data left intact |
| Abstention | Flagged cells and how many of them are real errors | Did "ask a human" point at real problems? |

There are also per-column metrics, which show *where* a method works.

**How to read results:** F1 alone hides safety. A method with F1 0.88 and 70 damaged cells (the fixed baseline on hospital) is not "better" than one with F1 0.86 and 0 damaged cells. Report precision, recall and damaged cells together.

> **Key idea.** Measure cell by cell, and always report damage next to F1. Precision and preservation measure safety; recall measures coverage.

---

## Chapter 14. Baselines and experimental protocol

### 14.1 Two baselines

1. **Fixed pipeline** ([baselines/fixed_pipeline.py](../baselines/fixed_pipeline.py)) uses **the same tools**, with no LLM and no judgement:
   1. placeholders = non-numeric values recurring in ≥ 3 columns;
   2. for every approximate dependency (confidence ≥ 0.9), majority-vote repair;
   3. for every normalization cluster, map variants to the most frequent one.

   Because the tools are identical, the difference between this baseline and the agent measures exactly what **judgement** adds: choosing, rejecting false patterns, abstaining, verifying.

2. **One-shot LLM** ([baselines/one_shot_llm.py](../baselines/one_shot_llm.py)) uses the same LLM and the same repair language. It gets a precomputed profile and answers **once** with a list of operations. The difference with the agent measures what **iteration** adds: looking again, testing, verifying.

### 14.2 Development versus held-out

During development we looked at the agent's runs **and** at the ground truth of hospital, flights, tax and soccer to understand failures. Those four are therefore **development datasets**: their scores are a bit flattering.

**Beers and rayyan are held out.** They are not run, and their answers are not inspected, until the code is frozen. Then everything is run once and the two groups are reported separately. This is what makes the held-out numbers honest.

Other honesty points for the report:

- one run per dataset (LLM runs vary);
- a free model;
- thresholds (such as the collateral 20%) set on development data.

> **Key idea.** The fixed baseline isolates the value of judgement; the one-shot baseline isolates the value of iteration. Development and held-out datasets are reported separately, and the code is frozen before the held-out runs.

---

# Part V — What happened

## Chapter 15. The journey: runs, bugs and fixes

This chapter is the real story. It is useful because each failure taught a design lesson.

### 15.1 Results over time (repair F1, agent)

| Round | Hospital | Soccer | Tax | Flights | What changed before this round |
|---|---|---|---|---|---|
| 1 | 0.10 (26 cells, P = 1.0) | – | – | – | First working agent |
| 2 | 0.48 (162 cells, 0 damaged) | – | – | – | Batched profiling, turn clock, pacing sentence |
| 3 | **0.86** (385 cells, 0 damaged) | 0.26 | 0.04 | 0.00 | Failing examples in verify, auto-mark hypotheses, multi-column plans |
| 4 | 0.39 (24 damaged) | 0.25 | 0.00 | 0.02 | Auto-verify, end-of-session rollback, ignore_values fix, batched dependency checks |
| 5 | – | – | – | 0.00 | Collateral check, prediction, re-check, temperature 0 |

Fixed baseline for comparison: hospital 0.88 (70 damaged), soccer 0.39 (90 damaged), tax 0.22 (27 damaged), flights 0.34 (199 damaged).

### 15.2 The bugs and what they taught

| Symptom | Cause | Fix | Lesson |
|---|---|---|---|
| 18 of 40 turns spent profiling, 1 column per call | One call per turn by this model | `profile_column` takes 6 columns | Batch at the tool level; don't hope for parallel calls |
| 9 turns lost on one failed check | Verify said "9 violations" but not *which* | Show failing examples | Error messages must be diagnosable |
| Soccer season repair impossible | Corrupted values put in `ignore_values` were also excluded from repair | Ignored values don't vote but can be repaired | Tool semantics can silently block correct repairs |
| Flights empties never fillable | Same cause | Same fix (offline: 2,171 correct vs 156 wrong) | – |
| An unverified repair counted in results | The run ended right after `apply` | Auto-verify plus end-of-session rollback | Guarantees belong in code |
| 299 correct cells rolled back | Leftover rows were fixed, but the big repair was never re-checked | Automatic re-check of failed repairs | Make the recovery path automatic |
| Stateavg: 20 damaged cells passed verification | The agent's postcondition restated its own repair | Collateral check | The agent must not write its own exam |
| Tax: same failing plan 3 times | No memory of failed plans | "Identical plan" warning plus prediction | Cheap guards save many turns |
| Hospital profile cut off at every start | Result over 6,000 characters | Tools shrink their own output | Check output sizes on every dataset |
| Flights: 8 turns of empty regex searches | The model wrote `\\d` instead of `\d` | Proposed: auto-fix when the column has no backslash | Models make systematic formatting mistakes |

### 15.3 Things verification correctly blocked

- **Soccer** "each team has one city": 985 changes, of which 704 would have damaged correct cells. Blocked.
- **Tax**: the agent tried to change `childexemp`, but the real error was in `haschild`. Blocked.
- **Flights** round 5: two plans with real flaws (one excluded the empty cells and skipped format variants; one produced `20:00 PM`). Predicted to fail.

These are strong examples for a presentation: the agent proposes, the harness disposes.

> **Key idea.** Most failures were not "the LLM is dumb". They were tool semantics, missing feedback, or missing guarantees, and each one was fixed structurally. The safety layer demonstrably prevented hundreds of damaged cells.

---

## Chapter 16. Lessons

1. **Safety and coverage pull in opposite directions.** The agent's precision is near 1.0 almost everywhere; its weakness is recall. The fixed baseline has higher recall and damages data.
2. **Feedback quality drives agent quality.** Every time a tool explained *why* something failed (examples, predicted verdicts), the agent recovered faster.
3. **Structure beats prompting.** Batching, clamping, auto-verification and the clock helped; prompt sentences barely did.
4. **"The metric improved" is not proof.** Self-chosen checks can be satisfied by wrong repairs. Use independent checks.
5. **The model is the ceiling.** With a free model making one tool call per turn, 60 turns go fast. Flights shows the limit: the correct repair is possible with the tools, but the model spends its budget exploring.
6. **Single runs are noisy.** Hospital swung from 0.86 to 0.39 mostly because of one interaction. Compare carefully.

---

# Part VI — Explaining and rebuilding

## Chapter 17. How to explain it

### 17.1 The 30-second pitch

> "I built an autonomous agent that cleans tables it has never seen. An LLM acts as the analyst: it investigates with tools, states hypotheses, and proposes repairs. But it never touches the data directly and never writes code. Repairs are typed plans that Python previews, applies, verifies independently, and rolls back if they don't pass. On the benchmark it is very precise, damaging almost no correct cells, while a rule-based pipeline with similar recall damages dozens. Its weakness is coverage, limited by the model and the turn budget."

### 17.2 The 2-minute walk-through (use one concrete example)

1. **Profile:** in hospital, the `State` column has 954 × `al`, 20 × `ak`, and rare values `xl` and `ax`.
2. **Hypothesis H1:** "xl and ax are corrupted versions of al".
3. **Evidence:** `query_rows` shows those 26 rows have Alabama cities. The dependency `ProviderNumber → State` has a clear majority `al` in each of their groups.
4. **Plan:** fill `State` from the `ProviderNumber` majority; postcondition: no `xl`/`ax` left.
5. **Preview:** 26 transitions `xl → al` / `ax → al`, predicted to pass.
6. **Apply:** verified automatically (changes present, nothing unexplained, postcondition 26 → 0, no other relationship got worse). H1 marked repaired.
7. **Evaluation (afterwards):** 26 / 26 correct, 0 damaged.

### 17.3 Questions you will get, and short answers

**"Why not let the LLM write pandas code? It would be more flexible."**
Safety, auditability and reliability. A closed repair language can be validated, logged, previewed and undone. Generated code can do anything, including deleting rows, and one bad line crashes the run.

**"How do you know it's not cheating?"**
The ground truth is loaded only in `run.py` after cleaning ends. The agent has no tool that reads files. There are no dataset or column names in the code. And there are held-out datasets that were never inspected during development.

**"Why is recall low?"**
By design the agent abstains when evidence is ambiguous, and it has 60 turns with a model that makes one call per turn. Each repair needs investigation. The fixed baseline gets recall by applying every rule everywhere, which is also why it damages correct data.

**"What does verification actually check? Isn't the LLM grading itself?"**
No. Python checks four things. The key one, the collateral check, uses relationships discovered in the original data that the agent did not choose. Example: it blocked a repair that passed the agent's own check but damaged 20 cells.

**"Why an agent instead of a better rule pipeline?"**
Rules apply everywhere, including where they're wrong (soccer: "team → one city" would have damaged 704 cells). The agent can reject a false pattern, abstain, and verify. The fixed baseline uses the same tools, so the comparison isolates the value of judgement.

**"Why no LangChain?"**
The loop is about 100 lines. The parts that matter (trimming, clock, request cap, rollback) need to be explicit and controllable.

**"Is it reproducible?"**
Temperature 0, a full trace of every call, the model name and settings saved per run. One run per dataset is a limitation, and it is stated.

**"What would you improve?"**
A stronger model, parallel tool calls, a halfway checkpoint, automatic correction of over-escaped regexes, and multiple runs per dataset (see Chapter 19).

---

## Chapter 18. Build it yourself: a milestone plan

Build it in this order. Each milestone ends with something you can **test without an LLM**.

**M1: Data and evaluation first.**
Download the data, load everything as strings, align on `index`. Write `evaluate(dirty, repaired, clean)`.
*Test:* `evaluate(dirty, dirty, clean)` must give 0 changed and 0 damaged; `evaluate(dirty, clean, clean)` must give recall 1.0.

**M2: Context and registry.**
`ToolContext` (`df`, `original`, log, version). A registry with Pydantic validation, `execute` that never raises, and a result cap.
*Test:* call a dummy tool with bad arguments and get an `{"error": ...}` dict, not a crash.

**M3: Read-only tools.**
Profiling, distinct values, row queries with structured conditions, dependencies, similarity.
*Test:* on hospital, `find_dependencies` lists `ProviderNumber → …`; `check_dependency` shows `birmingxam` as a minority with high similarity.

**M4: The repair language and lifecycle.**
Plan, operations and postconditions models; `compute_changes` on a copy; preview, apply (version check) and rollback.
*Test:* apply then roll back, and the table equals the original exactly.

**M5: Verification.**
Changes present, no unexplained changes, postconditions before and after, then the collateral check; prediction in preview; automatic re-check; end-of-session rollback.
*Test:* the cases in [tests/test_verification.py](../tests/test_verification.py) (the bad Stateavg repair fails; the corrective repair rescues the 299-cell repair).

**M6: Baseline without an LLM.**
The fixed pipeline on the same tools.
*Test:* it runs on all six datasets and produces metrics. You now have a number to beat.

**M7: The LLM client.**
OpenAI-compatible; rate limits, retries, request cap, temperature.
*Test:* `python scripts/check_llm.py` makes one tool call and gets a valid answer.

**M8: The loop, with a fake LLM first.**
Meta-tools, budget, clock, trimming, safety net. Test with a **scripted fake LLM** that replays fixed tool calls ([tests/test_loop_plumbing.py](../tests/test_loop_plumbing.py)).
*Test:* early `finish` is refused; a failed repair is rolled back at the end.

**M9: Prompt, then real runs.**
Write principles, not steps. Run one development dataset, read the trace, fix *tools* rather than *prompts* where possible, and repeat.

**M10: Protocol.**
Freeze the code, then run all methods on all datasets once, held-out included, and report the two groups separately.

**Habits that saved time in this project:**

- read the `trace.jsonl` of every run: the turn-by-turn story shows where turns are wasted;
- replay a failed repair **offline** (no LLM, no requests) to see whether the tool or the agent is at fault;
- measure the output size of every tool on every dataset;
- never tune on held-out data.

---

## Chapter 19. Limitations and future work

**Known limitations:**

- **Model-bound coverage.** The free model makes one tool call per turn and explores for a long time. Flights stays near 0 even though the tools can repair it.
- **60-turn budget.** It is a deliberate cost limit, but it caps recall.
- **Single runs** per dataset; results vary between runs.
- **Thresholds** (majority share 0.6, collateral 20%, ambiguity floor) were chosen on development data.
- **The collateral check needs a strong relationship** involving the repaired column; without one it is silent.
- **Some error types are out of reach by design.** Without world knowledge or a reference table, a wrong zip code with no supporting dependency cannot be corrected without guessing.

**Proposed next steps (not yet implemented):**

1. Automatically correct over-escaped regexes (`\\d` → `\d`) when the column contains no backslash. This would have saved about 8 turns on flights.
2. A halfway checkpoint message with the current state ("0 repairs applied, 4 hypotheses open").
3. A softer predicted-failure message: "fix the plan, or apply it and correct the rest".
4. A stronger model with parallel tool calls. About 1.1M input tokens per agent run in our logs.
5. Several runs per dataset, reporting mean and spread.
6. An optional "with rules" condition: give the agent the benchmark's `fd_rule.txt` as hints and measure the difference.

---

# Appendices

## A. Glossary

| Term | Meaning |
|---|---|
| Agent | An LLM that chooses actions (tool calls) in a loop |
| Tool | A Python function with a validated argument contract |
| Functional dependency A → B | Rows with equal A should have equal B |
| Confidence | Share of rows (in groups of 2 or more) agreeing with their group's majority |
| Support | Number of rows in groups of size 2 or more backing a dependency |
| Placeholder | A value meaning "missing" (`empty`, `N/A`) |
| Shape | A value abstracted to A/a/9 classes (`07:10 AM` → `99:99 AA`) |
| Preview | Changes computed on a copy, not yet applied |
| Postcondition | A check the repair declares must hold afterwards |
| Vacuous | A postcondition that already held before the repair (proves nothing) |
| Collateral check | Independent check that strong relationships did not get worse |
| Abstention | Deliberately not repairing; flagging for a human instead |
| Development / held-out | Datasets used to improve the system, versus datasets kept unseen until the end |

## B. Where things are

| Concept | File |
|---|---|
| Loading data | [tools/data.py](../tools/data.py) |
| Context and repair log | [tools/context.py](../tools/context.py) |
| Registry, clamping, schemas | [tools/registry.py](../tools/registry.py) |
| Profiling and shapes | [tools/profiling.py](../tools/profiling.py) |
| Row filters | [tools/conditions.py](../tools/conditions.py) |
| Distinct values, row queries | [tools/explore.py](../tools/explore.py) |
| Dependencies | [tools/dependencies.py](../tools/dependencies.py) |
| Similar values | [tools/similarity.py](../tools/similarity.py) |
| Repair language and lifecycle | [tools/repair.py](../tools/repair.py) |
| Verification, collateral, prediction | [tools/verify.py](../tools/verify.py) |
| Agent loop | [agent/loop.py](../agent/loop.py) |
| LLM client | [agent/llm.py](../agent/llm.py) |
| Prompts | [agent/prompts.py](../agent/prompts.py) |
| Hypotheses, flags, finish | [agent/meta_tools.py](../agent/meta_tools.py), [agent/state.py](../agent/state.py) |
| Run report | [agent/report.py](../agent/report.py) |
| Metrics | [evaluation/evaluate.py](../evaluation/evaluate.py) |
| Baselines | [baselines/](../baselines/) |
| Tests | [tests/](../tests/) |

## C. Commands

```
python scripts/download_data.py                       # get the datasets
python scripts/check_llm.py                           # test the LLM connection / tool calling
python -m tests.test_loop_plumbing                    # loop mechanics, fake LLM
python -m tests.test_verification                     # verification on real cases
python run.py --method fixed    --dataset all         # baseline, no LLM
python run.py --method one_shot --dataset all         # one LLM call per dataset
python run.py --method agent    --dataset hospital    # the agent (60 requests max)
```

Each run writes `runs/<method>/<dataset>/` containing `repaired.csv`, `metrics.json`, `run_info.json`, plus `trace.jsonl` and `report.md` for the agent.
