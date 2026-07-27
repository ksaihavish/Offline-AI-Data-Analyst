"""LLM Summarizer implementation with integrated guard checks."""

import logging
from typing import Any

import polars as pl

from backend.config.constants import MAX_SUMMARY_SAMPLE_ROWS
from backend.guard.guard import SummaryGuard
from backend.interfaces.base_llm_client import BaseLLMClient
from backend.llm.exceptions import LLMError
from backend.llm.prompt_loader import load_prompt
from backend.models.chart import ChartSpec
from backend.models.result import ExecutionResult
from backend.summarizer.exceptions import InventedNumberError

logger = logging.getLogger(__name__)


def _as_float(value: Any) -> float:
    """Narrow a Polars scalar aggregate (a broad static union) to float."""
    return float(value)


def _format_values_as_strings(obj: Any) -> Any:
    """Recursively convert all numeric values into strings to present to the LLM."""
    if isinstance(obj, (int, float)):
        # Format floats to 2 decimal places to be neat
        if isinstance(obj, float):
            return f"{obj:.2f}".rstrip("0").rstrip(".")
        return str(obj)
    elif isinstance(obj, dict):
        return {str(k): _format_values_as_strings(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_format_values_as_strings(item) for item in obj]
    return obj


def _compute_highlights(result: ExecutionResult) -> dict[str, Any]:
    """Verified, code-computed figures the Summarizer may cite.

    The LLM never computes a number (Rule 1); this derives the headline facts
    — total, average, range, highest/lowest group — from the result data so the
    reply can be information-dense while every figure stays checkable. These are
    added to the summary view, so the Guard whitelists them automatically.
    """
    if not result.data:
        return {}
    try:
        df = pl.DataFrame(result.data)
    except Exception:
        return {}

    # A distribution result already carries its own stats per row — the generic
    # aggregate path would pick a meaningless "value column" from them.
    if {"min", "max", "median", "outliers"}.issubset(df.columns):
        return {}

    # Correlation results carry r + p_value; min/max/total are meaningless on
    # them, so interpret them instead of running the generic aggregate path.
    if "r" in df.columns and "p_value" in df.columns:
        r = _as_float(df["r"][0])
        p = _as_float(df["p_value"][0])
        strength = "strong" if abs(r) >= 0.7 else "moderate" if abs(r) >= 0.4 else "weak"
        direction = "positive" if r > 0 else "negative" if r < 0 else "no"
        return {
            "correlation_r": round(r, 3),
            "p_value": round(p, 4),
            "strength": strength,
            "direction": direction,
            "statistically_significant": p <= 0.05,
        }

    numeric = [c for c in df.columns if df[c].dtype.is_numeric()]
    if not numeric:
        return {}
    value_col = numeric[-1]
    col = df[value_col].drop_nulls()
    if col.is_empty():
        return {}

    highlights: dict[str, Any] = {
        "value_column": value_col,
        "total": round(_as_float(col.sum()), 2),
        "mean": round(_as_float(col.mean() or 0.0), 2),
        "min": round(_as_float(col.min()), 2),
        "max": round(_as_float(col.max()), 2),
    }
    labels = [c for c in df.columns if c not in numeric]
    if labels and df.height > 1:
        label = labels[0]
        ordered = df.sort(value_col, descending=True, nulls_last=True)
        top, bottom = ordered.head(1), ordered.tail(1)
        highlights["highest"] = {
            "label": str(top[label][0]),
            "value": round(_as_float(top[value_col][0]), 2),
        }
        highlights["lowest"] = {
            "label": str(bottom[label][0]),
            "value": round(_as_float(bottom[value_col][0]), 2),
        }
    return highlights


def build_summary_view(result: ExecutionResult) -> dict[str, Any]:
    """Return a bounded view of the result for the LLM and the Guard.

    The Summarizer must never be handed every row: a large result renders to
    hundreds of megabytes, which no context window accepts and no local model
    survives. It gets the shape, the counts, the gaps, and a sample.

    The Guard checks the reply against this same view, so the two always agree
    on what counts as a verified number — a number the model was never shown
    is one it invented.
    """
    return {
        "row_count": result.row_count,
        "columns": result.columns,
        "source_columns": result.source_columns,
        "aggregations_applied": result.aggregations_applied,
        "operation": result.operation,
        "is_empty": result.is_empty,
        "sample_is_partial": len(result.data) > MAX_SUMMARY_SAMPLE_ROWS,
        "data": result.data[:MAX_SUMMARY_SAMPLE_ROWS],
        "highlights": _compute_highlights(result),
        "dropped_refs": [d.model_dump() for d in result.dropped_refs],
    }


_AGG_SUFFIXES = ("_mean", "_sum", "_median", "_min", "_max", "_count")


def _clean_col(name: str) -> str:
    """Strip the aggregation suffix group_agg adds (e.g. 'Total Revenue_mean')."""
    for suffix in _AGG_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _fmt(value: Any) -> str:
    """Format a number for prose: thousands separators, at most 2 decimals."""
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        if isinstance(value, float) and value == int(value):
            value = int(value)
        if isinstance(value, int):
            return f"{value:,}"
        return f"{value:,.2f}".rstrip("0").rstrip(".")
    return str(value)


def build_deterministic_summary(result: ExecutionResult, charts: list[ChartSpec]) -> dict[str, Any]:
    """A rich, correct summary computed entirely from verified results.

    The LLM never has to invent narrative substance: every figure here is
    derived from the executed result (via the highlights), so the written
    answer is specific and accurate regardless of model quality — the LLM only
    adds fluency on top, and when it can't, this stands on its own.
    """
    h = _compute_highlights(result)
    op = (result.operation or "").lower()
    cols = result.source_columns or result.columns
    n = result.row_count
    observations: list[str] = []

    if op == "distribution" and result.data:
        r0 = result.data[0]
        colname = r0.get("column") or (cols[0] if cols else "the column")
        lo, hi = _fmt(r0.get("min")), _fmt(r0.get("max"))
        med, avg = _fmt(r0.get("median")), _fmt(r0.get("mean"))
        q1, q3 = _fmt(r0.get("q1")), _fmt(r0.get("q3"))
        std, cnt = _fmt(r0.get("std")), _fmt(r0.get("count"))
        n_out = r0.get("outliers", 0)
        out_phrase = f"{_fmt(n_out)} outliers detected" if n_out else "no outliers detected"
        summary = (
            f"{colname} ranges from {lo} to {hi}, with a median of {med} "
            f"and a mean of {avg}; {out_phrase} (IQR method)."
        )
        observations = [
            f"Quartiles — Q1 {q1}, median {med}, Q3 {q3}.",
            f"Spread — min {lo}, max {hi}, std {std}.",
            f"{out_phrase} beyond 1.5×IQR, of {cnt} values.",
        ]
    elif "correlation_r" in h:
        pair = " and ".join(cols[:2]) if len(cols) >= 2 else "the two variables"
        sig = "significant" if h["statistically_significant"] else "not significant"
        summary = (
            f"{pair} show a {h['strength']} {h['direction']} correlation "
            f"(r = {_fmt(h['correlation_r'])}); this is {sig} (p = {_fmt(h['p_value'])})."
        )
        observations = [
            f"Pearson r = {_fmt(h['correlation_r'])} ({h['strength']} {h['direction']}).",
            f"p-value {_fmt(h['p_value'])}: {sig} at the 0.05 level.",
        ]
    elif not h.get("value_column"):
        summary = f"The result returned {_fmt(n)} rows across {', '.join(result.columns)}."
    else:
        vcol = _clean_col(h["value_column"])
        total, mean, mn, mx = h.get("total"), h.get("mean"), h.get("min"), h.get("max")
        highest, lowest = h.get("highest"), h.get("lowest")
        if op == "time_resample":
            peak = f", peaking at {_fmt(highest['value'])} in {highest['label']}" if highest else ""
            summary = (
                f"Over {_fmt(n)} periods, {vcol} averages {_fmt(mean)} and ranges "
                f"from {_fmt(mn)} to {_fmt(mx)}{peak}."
            )
            observations = [
                f"Peak {_fmt(mx)}" + (f" in {highest['label']}." if highest else "."),
                f"Low {_fmt(mn)}" + (f" in {lowest['label']}." if lowest else "."),
                f"Average per period {_fmt(mean)}; total {_fmt(total)}.",
            ]
        elif highest and lowest:
            summary = (
                f"Across {_fmt(n)} groups, {vcol} is highest for {highest['label']} "
                f"({_fmt(highest['value'])}) and lowest for {lowest['label']} "
                f"({_fmt(lowest['value'])}); average {_fmt(mean)}, total {_fmt(total)}."
            )
            observations = [
                f"Highest: {highest['label']} at {_fmt(highest['value'])}.",
                f"Lowest: {lowest['label']} at {_fmt(lowest['value'])}.",
                f"Average per group {_fmt(mean)} (range {_fmt(mn)} to {_fmt(mx)}).",
                f"Combined total {_fmt(total)}.",
            ]
        elif op == "min_max":
            summary = f"{vcol} ranges from {_fmt(mn)} to {_fmt(mx)}."
            observations = [f"Minimum {_fmt(mn)}.", f"Maximum {_fmt(mx)}."]
        else:
            verb = {"sum": "sum", "mean": "average", "median": "median"}.get(op)
            value = total if op == "sum" else mean
            summary = (
                f"The {verb} of {vcol} is {_fmt(value)}." if verb else f"{vcol} is {_fmt(value)}."
            )
            observations = [f"Computed from {_fmt(n)} row(s)."]

    for c in charts[:1]:
        series = ", ".join(s.name for s in c.series) or c.y_axis.column
        observations.append(
            f"Shown as a {c.chart_type.value} chart of {series} by {c.x_axis.column}."
        )

    # Own up to dropped steps plainly, in the summary itself (Rule 8).
    for ref in result.dropped_refs[:2]:
        summary += f" Step {ref.step_index} was skipped: {ref.detail}."

    return {"summary": summary, "observations": observations[:5]}


class LLMSummarizer:
    """Summarizes execution results via an LLM, guarded against hallucinated numbers."""

    def __init__(self, llm_client: BaseLLMClient):
        self._llm = llm_client
        self._guard = SummaryGuard()

    async def summarize(self, result: ExecutionResult, charts: list[ChartSpec]) -> dict[str, Any]:
        """Summarize the results using LLM + Guard, falling back on error."""
        # 1. Reduce to a bounded view, then format all numbers as strings
        summary_view = build_summary_view(result)
        formatted_result = _format_values_as_strings(summary_view)

        # Send only lightweight chart descriptors — NOT the embedded data_rows,
        # which can be huge and bloat the prompt (and slow the model). The chart
        # values already reach the model through the results sample + highlights.
        chart_descriptors = [
            {
                "type": c.chart_type.value,
                "title": c.title,
                "x": c.x_axis.column,
                "y": c.y_axis.column,
                "series": [s.name for s in c.series],
            }
            for c in charts
        ]
        formatted_charts = _format_values_as_strings(chart_descriptors)

        overrides = [c.override.model_dump() for c in charts if c.override]
        formatted_overrides = _format_values_as_strings(overrides)

        prompt_template = load_prompt("summarizer")
        prompt = prompt_template.format(
            results=formatted_result,
            highlights=formatted_result.get("highlights", {}),
            charts=formatted_charts,
            dropped_steps=formatted_result.get("dropped_refs", []),
            overrides=formatted_overrides,
        )

        try:
            # 2. Invoke the LLM
            response_json = await self._llm.generate_json(prompt)

            summary = response_json.get("summary", "")
            observations = response_json.get("observations", [])

            combined_text = summary + " " + " ".join(observations)

            # 3. Police the output via Guard, against exactly what the model saw
            self._guard.validate(combined_text, summary_view)

            return {"summary": summary, "observations": observations[:5]}

        except (LLMError, InventedNumberError, ValueError, KeyError) as e:
            logger.warning(
                "Summarizer failed validation or hit an LLM error: %s. Using fallback.",
                e,
            )
            # 4. Serve the rich deterministic summary — specific and correct
            # from the verified results, never a bland template.
            return build_deterministic_summary(result, charts)
