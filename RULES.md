# RULES — Offline Data Analysis Chatbot

These rules are immutable for the life of the project.
Every contributor and every LLM prompt must respect them.

---

## 1. THE LLM NEVER COMPUTES A NUMBER

It interprets user intent into a **Plan** (column names + operation names
only) and writes the natural-language summary from **verified results**.
Every number a user sees comes from the **Executor**.

## 2. THE PIPELINE, PER TURN

```
message
  → Turn Router  (code first, LLM only if code can't classify)
  → Planner      (LLM call 1 — receives ConversationContext)
  → Validator    (code — rejects bad refs, logs DropReason)
  → Executor     (code — Polars / DuckDB, deterministic)
  → ChartBuilder (code — produces ChartSpec from ShapeProfile)
  → Replier      (LLM call 2 — writes summary from verified results)
  → Guard        (code — strips any invented numbers)
  → Chat
```

Nothing bypasses the **Validator**.  
Nothing bypasses the **Executor**.  
**Max 2 LLM calls per turn**; cached or non-analytical turns cost less.

## 3. INTERFACES ARE SACRED

`interfaces/` contains abstract base classes.  
**NEVER modify them.** Add behaviour by creating new files that extend them.

## 4. CHARTS ARE DATA, NOT DRAWINGS

Charts exist only as `ChartSpec` objects — typed, renderer-agnostic,
built by the backend with **computed values embedded**.  
Frontend adapters are pure functions: `ChartSpec` in → renderer props out.

## 5. CHART TYPE SELECTION IS STATISTICAL

A `ShapeProfile` computed from the result data drives a documented rule
table. If the Plan expresses a chart preference and the shape disagrees,
**shape wins**.

## 6. CODE HYGIENE

- One responsibility per file.
- Nothing over **400 lines**.
- Type hints **everywhere**.
- No global state.
- No magic numbers — use **constants and enums**.

## 7. DETERMINISM

Same data + same plan = **identical output**.  
Temperature 0, fixed seeds, no wall-clock in logic.

## 8. ERROR PHILOSOPHY

Drop invalid plan steps with a recorded reason (`dropped_refs`).  
Never invent substitutes. Never crash the pipeline.  
The summary mentions gaps **honestly**.

## 9. BEFORE ANY FEATURE WORK

State the plan, list files, ask for missing context, **WAIT**.

## 10. OUTPUT HYGIENE

Output diffs, not full-file rewrites.  
Never repeat shown code.
