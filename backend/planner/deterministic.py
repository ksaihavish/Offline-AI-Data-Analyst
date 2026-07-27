"""Deterministic (rules-based) planner — a fast path before the LLM.

Turns the common, well-structured analytical questions straight into a Plan
without an LLM call. It is intentionally CONSERVATIVE: when a request is
ambiguous, compositional, or references columns it can't resolve, it returns
None and the LLM planner takes over. Nothing is lost — only the frequent,
unambiguous cases become instant, model-independent, and always correct.
"""

from __future__ import annotations

import difflib
import re

from backend.config.enums import ChartType, DType, OperationType
from backend.models.plan import ColumnRef, Plan, PlanStep
from backend.models.profile import DatasetProfile

_MEASURE = {DType.NUMERIC}
_GROUP = {DType.CATEGORICAL, DType.DATE}

# Aggregation word -> canonical agg name used by the operations.
_AGG_WORDS: dict[str, str] = {
    "average": "mean",
    "avg": "mean",
    "mean": "mean",
    "sum": "sum",
    "total": "sum",
    "median": "median",
    "count": "count",
    "number": "count",
    "min": "min",
    "minimum": "min",
    "max": "max",
    "maximum": "max",
}
_AGG_RE = re.compile(
    r"\b(average|avg|mean|sum|total|median|count|number|min|minimum|max|maximum)\b", re.I
)
_GROUP_SPLIT = re.compile(
    r"\bby\b|\bper\b|\bfor each\b|\bgrouped by\b|\bbroken down by\b|\bbreakdown by\b", re.I
)
_SINGLE_OP = {
    "mean": OperationType.MEAN,
    "sum": OperationType.SUM,
    "median": OperationType.MEDIAN,
    "min": OperationType.MIN_MAX,
    "max": OperationType.MIN_MAX,
}
_INTERVALS = {
    "day": "1d",
    "daily": "1d",
    "week": "1w",
    "weekly": "1w",
    "month": "1mo",
    "monthly": "1mo",
    "year": "1y",
    "yearly": "1y",
    "annual": "1y",
    "quarter": "1q",
    "quarterly": "1q",
}


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _singular(token: str) -> str:
    """Cheap plural fold so "products"->"product" and "countries"->"country"."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


# Analytics synonyms: the user's vocabulary <-> the column's vocabulary. Kept
# tight on purpose — generic words (total, unit, number) are excluded because
# they appear inside many column names and would over-match.
_SYNONYMS_RAW: dict[str, set[str]] = {
    "sales": {"revenue", "amount", "turnover"},
    "revenue": {"sales", "amount", "turnover"},
    "profit": {"margin", "income", "earnings", "gain"},
    "margin": {"profit"},
    "cost": {"expense", "cogs", "spend"},
    "price": {"rate"},
    "quantity": {"qty", "volume"},
    "qty": {"quantity", "volume"},
    "customer": {"client", "buyer"},
    "client": {"customer", "buyer"},
    "product": {"item", "sku", "goods"},
    "item": {"product", "sku", "goods"},
    "region": {"area", "zone", "territory"},
    "country": {"nation"},
    "category": {"segment", "class"},
    "discount": {"markdown", "rebate"},
}
# Singularised so plural-folded tokens ("sales" -> "sale") still resolve.
_SYNONYMS: dict[str, set[str]] = {
    _singular(k): {_singular(v) for v in vs} for k, vs in _SYNONYMS_RAW.items()
}


def _related(a: str, b: str) -> bool:
    """True if two (singular) tokens are the same or known analytics synonyms."""
    return a == b or b in _SYNONYMS.get(a, set()) or a in _SYNONYMS.get(b, set())


def _find_column(
    fragment: str, profile: DatasetProfile, dtypes: set[DType] | None = None
) -> str | None:
    """Best column referenced in the fragment, optionally typed.

    Layered, most-confident first — exact whole-name, then every significant
    token present, then analytics synonyms (sales<->revenue), then fuzzy
    (typos/morphology). The first two tiers are unchanged; the last two only
    add matches where nothing matched before. Returns None when nothing fits —
    the caller then defers to the LLM.
    """
    normalised = _norm(fragment)
    frag = f" {normalised} "
    frag_tokens = {_singular(t) for t in normalised.split()}
    best: tuple[float, str] | None = None
    for name, col in profile.columns.items():
        if dtypes is not None and col.dtype not in dtypes:
            continue
        nname = _norm(name)
        if not nname:
            continue
        col_tokens = [_singular(t) for t in nname.split() if len(t) >= 3]

        if f" {nname} " in frag:
            score = 100.0 + len(nname)  # tier 1: exact whole-name phrase
        elif col_tokens and all(t in frag_tokens for t in col_tokens):
            score = 60.0 + sum(len(t) for t in col_tokens)  # tier 2: all tokens
        else:
            related = sum(1 for ct in col_tokens for ft in frag_tokens if _related(ct, ft))
            if related:
                score = 30.0 + related  # tier 3: synonym overlap
            else:
                ratio = max(
                    (
                        difflib.SequenceMatcher(None, ft, ct).ratio()
                        for ft in frag_tokens
                        for ct in col_tokens
                        if len(ft) >= 4 and len(ct) >= 4
                    ),
                    default=0.0,
                )
                score = 10.0 + ratio if ratio >= 0.85 else 0.0  # tier 4: fuzzy

        if score and (best is None or score > best[0]):
            best = (score, name)
    return best[1] if best else None


class DeterministicPlanner:
    """Parses a message into a Plan for the common cases, else returns None."""

    def parse(self, message: str, profile: DatasetProfile) -> Plan | None:
        text = message.strip()
        if not text:
            return None

        # Correlation owns the "between X and Y" phrasing (its 'and' is fine).
        plan = self._correlation(text, profile)
        if plan is not None:
            return plan

        # Genuinely compositional requests ("mean X AND total Y") are left to
        # the LLM. Requiring the "and" conjunction is essential: column names
        # like "Total Revenue" / "Average Cost" contain aggregation words, so
        # counting agg-words alone wrongly bailed on the most common measures.
        if " and " in f" {text.lower()} " and len(_AGG_RE.findall(text)) >= 2:
            return None

        for matcher in (
            self._top_n,
            self._distribution,
            self._over_time,
            self._group_agg,
            self._aggregate,
        ):
            plan = matcher(text, profile)
            if plan is not None:
                return plan
        return None

    # --- matchers -----------------------------------------------------
    def _correlation(self, text: str, profile: DatasetProfile) -> Plan | None:
        if not re.search(r"\b(correlation|correlate|relationship|associat\w*)\b", text, re.I):
            return None
        m = re.search(r"between\s+(.+?)\s+and\s+(.+)$", text, re.I)
        a = b = None
        if m:
            a = _find_column(m.group(1), profile, _MEASURE)
            b = _find_column(m.group(2), profile, _MEASURE)
        if not (a and b):
            frag = f" {_norm(text)} "
            nums = [n for n in profile.numeric_columns() if f" {_norm(n)} " in frag]
            if len(nums) >= 2:
                a, b = nums[0], nums[1]
        if a and b and a != b:
            return Plan(
                steps=[
                    PlanStep(
                        operation=OperationType.CORRELATION,
                        target_columns=[ColumnRef(name=a), ColumnRef(name=b)],
                        description=f"Correlation between {a} and {b}",
                    )
                ],
                chart_preference=ChartType.SCATTER,
                title=f"Correlation: {a} vs {b}",
            )
        return None

    def _top_n(self, text: str, profile: DatasetProfile) -> Plan | None:
        m = re.search(r"\b(top|bottom|highest|lowest)\b\s*(\d+)?", text, re.I)
        if not m:
            return None
        descending = m.group(1).lower() in ("top", "highest")
        n = int(m.group(2)) if m.group(2) else 10
        by = re.search(r"\bby\s+(.+)$", text, re.I)
        measure = (
            _find_column(by.group(1), profile, _MEASURE)
            if by
            else _find_column(text, profile, _MEASURE)
        )
        if not measure:
            return None
        label = _find_column(text[m.end() : by.start()], profile, _GROUP) if by else None
        if label:
            agg_col = f"{measure}_sum"
            return Plan(
                steps=[
                    PlanStep(
                        operation=OperationType.GROUP_AGG,
                        target_columns=[ColumnRef(name=measure)],
                        group_by=[ColumnRef(name=label)],
                        parameters={"aggregations": [{"column": measure, "agg": "sum"}]},
                        description=f"Sum {measure} by {label}",
                    ),
                    PlanStep(
                        operation=OperationType.TOP_N,
                        parameters={"n": n, "sort_by": agg_col, "descending": descending},
                        description=f"Top {n} by {agg_col}",
                    ),
                ],
                chart_preference=ChartType.BAR,
                title=f"Top {n} {label} by {measure}",
            )
        return Plan(
            steps=[
                PlanStep(
                    operation=OperationType.TOP_N,
                    parameters={"n": n, "sort_by": measure, "descending": descending},
                    description=f"Top {n} by {measure}",
                )
            ],
            chart_preference=ChartType.BAR,
            title=f"Top {n} by {measure}",
        )

    def _distribution(self, text: str, profile: DatasetProfile) -> Plan | None:
        if not re.search(
            r"\b(distribution|distributions|outlier|outliers|anomaly|anomalies|spread|describe)\b",
            text,
            re.I,
        ):
            return None
        col = _find_column(text, profile, _MEASURE)
        if not col:
            return None
        return Plan(
            steps=[
                PlanStep(
                    operation=OperationType.DISTRIBUTION,
                    target_columns=[ColumnRef(name=col)],
                    description=f"Distribution of {col}",
                )
            ],
            title=f"Distribution of {col}",
        )

    def _over_time(self, text: str, profile: DatasetProfile) -> Plan | None:
        interval = "1mo" if re.search(r"\bover\s*time\b|\btrend\b", text, re.I) else None
        unit = re.search(
            r"\bby\s+(day|daily|week|weekly|month|monthly|year|yearly|annual|quarter|quarterly)\b",
            text,
            re.I,
        )
        if unit:
            interval = _INTERVALS[unit.group(1).lower()]
        if interval is None:
            return None
        dates = profile.temporal_columns()
        if not dates:
            return None
        measure = _find_column(text, profile, _MEASURE)
        agg = "mean" if re.search(r"\b(average|avg|mean)\b", text, re.I) else "sum"
        return Plan(
            steps=[
                PlanStep(
                    operation=OperationType.TIME_RESAMPLE,
                    target_columns=[ColumnRef(name=measure)] if measure else [],
                    group_by=[ColumnRef(name=dates[0])],
                    parameters={"interval": interval, "aggregation": agg},
                    description=f"{measure or 'records'} over time ({interval})",
                )
            ],
            chart_preference=ChartType.LINE,
            title=f"{measure or 'Records'} over time",
        )

    def _group_agg(self, text: str, profile: DatasetProfile) -> Plan | None:
        parts = _GROUP_SPLIT.split(text, maxsplit=1)
        if len(parts) < 2:
            return None
        left, right = parts[0], parts[1]
        group = _find_column(right, profile, _GROUP)
        if not group:
            return None
        measure = _find_column(left, profile, _MEASURE)
        count_intent = bool(re.search(r"\bcount\b|\bnumber of\b|\bhow many\b", text, re.I))
        am = _AGG_RE.search(left)
        agg = _AGG_WORDS.get(am.group(1).lower(), "mean") if am else "mean"

        if measure and agg != "count":
            return Plan(
                steps=[
                    PlanStep(
                        operation=OperationType.GROUP_AGG,
                        target_columns=[ColumnRef(name=measure)],
                        group_by=[ColumnRef(name=group)],
                        parameters={"aggregations": [{"column": measure, "agg": agg}]},
                        description=f"{agg} of {measure} by {group}",
                    )
                ],
                chart_preference=ChartType.BAR,
                title=f"{measure} by {group}",
            )
        # Only fall back to counting rows per group when counting is the explicit
        # intent — never silently when a named measure couldn't be resolved
        # (e.g. "average order id by region" defers to the LLM / clarification).
        if count_intent:
            return Plan(
                steps=[
                    PlanStep(
                        operation=OperationType.GROUP_AGG,
                        group_by=[ColumnRef(name=group)],
                        parameters={"aggregations": [{"column": group, "agg": "count"}]},
                        description=f"Count by {group}",
                    )
                ],
                chart_preference=ChartType.BAR,
                title=f"Count by {group}",
            )
        return None

    def _aggregate(self, text: str, profile: DatasetProfile) -> Plan | None:
        am = _AGG_RE.search(text)
        if not am:
            return None
        agg = _AGG_WORDS[am.group(1).lower()]
        rest = text[am.end() :]

        if agg == "count":
            col = _find_column(rest, profile) or _find_column(text, profile)
            return Plan(
                steps=[
                    PlanStep(
                        operation=OperationType.COUNT,
                        target_columns=[ColumnRef(name=col)] if col else [],
                        description=f"Count of {col}" if col else "Count of rows",
                    )
                ],
                title=f"Count of {col}" if col else "Row count",
            )

        col = _find_column(rest, profile, _MEASURE) or _find_column(text, profile, _MEASURE)
        if not col:
            return None
        return Plan(
            steps=[
                PlanStep(
                    operation=_SINGLE_OP[agg],
                    target_columns=[ColumnRef(name=col)],
                    description=f"{agg} of {col}",
                )
            ],
            title=f"{agg.title()} of {col}",
        )
