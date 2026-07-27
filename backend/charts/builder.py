"""Chart Builder implementation to determine shape and select chart specs."""

import math
from typing import Any

import diskcache
import polars as pl

from backend.config import constants
from backend.config.enums import ChartType, DType
from backend.interfaces.base_chart_builder import BaseChartBuilder
from backend.models.chart import (
    AnnotationSpec,
    AxisSpec,
    ChartOverride,
    ChartSpec,
    DashboardSpec,
    KPISpec,
    SeriesSpec,
)
from backend.models.plan import Plan
from backend.models.result import ExecutionResult
from backend.models.shape import ShapeProfile
from backend.operations.op_correlation import student_t_cdf


def _map_pl_dtype(pl_dtype: pl.DataType) -> DType:
    """Map Polars DataType to config DType."""
    if pl_dtype.is_numeric():
        return DType.NUMERIC
    elif pl_dtype.is_temporal():
        return DType.DATE
    elif pl_dtype == pl.Boolean or pl_dtype == pl.Categorical or pl_dtype == pl.String:
        return DType.CATEGORICAL
    return DType.UNKNOWN


def _prepare_df_and_axes(df: pl.DataFrame) -> tuple[pl.DataFrame, str | None, list[str]]:
    """Infer x and y columns, and cast x to Date if it's a date string."""
    x_col = None
    y_cols = []

    # 1. Look for Date column
    for col in df.columns:
        dt = _map_pl_dtype(df[col].dtype)
        if dt == DType.DATE:
            x_col = col
            break

    # 2. Look for string column that can be parsed as Date
    if not x_col:
        for col in df.columns:
            if df[col].dtype == pl.String:
                val = df[col].drop_nulls().head(1)
                if not val.is_empty():
                    first_val = val[0]
                    try:
                        import datetime

                        datetime.date.fromisoformat(str(first_val))
                        x_col = col
                        df = df.with_columns(pl.col(col).str.to_date(strict=False))
                        break
                    except ValueError:
                        pass

    # 3. Look for Categorical/String
    if not x_col:
        for col in df.columns:
            dt = _map_pl_dtype(df[col].dtype)
            if dt == DType.CATEGORICAL:
                x_col = col
                break

    # 4. Fallback to first column
    if not x_col and df.columns:
        x_col = df.columns[0]

    # Infer y columns
    for col in df.columns:
        if col == x_col:
            continue
        if _map_pl_dtype(df[col].dtype) == DType.NUMERIC:
            y_cols.append(col)

    return df, x_col, y_cols


class ChartBuilder(BaseChartBuilder):
    """Computes dataset shape profile and applies rule table to select best ChartSpec."""

    def __init__(self, cache: diskcache.Cache | None = None):
        self._cache = cache

    def compute_shape(self, result: ExecutionResult) -> ShapeProfile:
        """Compute the ShapeProfile of execution result data."""
        if not result.data:
            return ShapeProfile()

        raw_df = pl.DataFrame(result.data)
        df, x_col, y_cols = _prepare_df_and_axes(raw_df)
        n_rows = len(df)

        x_dtype = _map_pl_dtype(df[x_col].dtype) if x_col else DType.UNKNOWN
        y_dtype = _map_pl_dtype(df[y_cols[0]].dtype) if y_cols else DType.UNKNOWN

        # 2. Basic stats
        cardinality = df[x_col].n_unique() if x_col else 0

        has_negatives = {}
        outlier_count = {}
        skewness = {}
        sums_to_whole = False

        for col in y_cols:
            col_data = df[col].drop_nulls()
            if col_data.is_empty():
                has_negatives[col] = False
                outlier_count[col] = 0
                skewness[col] = 0.0
                continue

            has_negatives[col] = (col_data < 0).any()

            # Sums to whole check (approx 1.0 or 100.0, +-1%)
            col_sum = col_data.sum()
            if (0.99 <= col_sum <= 1.01) or (99.0 <= col_sum <= 101.0):
                sums_to_whole = True

            # Outliers count via IQR
            q1 = col_data.quantile(0.25)
            q3 = col_data.quantile(0.75)
            if q1 is not None and q3 is not None:
                iqr = q3 - q1
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
                outlier_count[col] = int(((col_data < lower) | (col_data > upper)).sum())

            # Skewness
            skewness[col] = col_data.skew() or 0.0

        # 3. Check is_time
        is_time = False
        if x_col and x_dtype == DType.DATE and n_rows >= 2:
            sorted_x = df[x_col].sort()
            is_monotonic = (df[x_col] == sorted_x).all() or (df[x_col] == sorted_x.reverse()).all()

            # Check regularly spaced
            try:
                diffs = df[x_col].cast(pl.Int64).diff().drop_nulls()
                is_regular = diffs.n_unique() == 1
            except Exception:
                is_regular = False

            is_time = is_monotonic and is_regular

        # 4. Correlation
        corr_r = None
        corr_p = None
        if len(y_cols) == 1 and x_dtype == DType.NUMERIC and x_col is not None:
            # We have exactly two numeric columns (x and y_cols[0])
            c1, c2 = x_col, y_cols[0]
            non_nulls = df.select(pl.col(c1), pl.col(c2)).drop_nulls()
            n = len(non_nulls)
            if n >= 3:
                r = df.select(pl.corr(c1, c2)).item()
                if r is not None and not math.isnan(r):
                    corr_r = r
                    try:
                        r2 = r**2
                        if r2 >= 1.0:
                            corr_p = 0.0
                        else:
                            t = r * math.sqrt((n - 2) / (1.0 - r2))
                            corr_p = 2.0 * (1.0 - student_t_cdf(abs(t), n - 2))
                    except ZeroDivisionError:
                        corr_p = 0.0

        # 5. Dominance ratio
        dominance_ratio = 0.0
        if x_col and x_dtype == DType.CATEGORICAL and n_rows > 0:
            counts = df[x_col].value_counts()
            if not counts.is_empty():
                max_count = counts.select(pl.col("count").max()).item()
                dominance_ratio = max_count / n_rows

        return ShapeProfile(
            n_rows=n_rows,
            n_series=len(y_cols),
            x_dtype=x_dtype,
            y_dtype=y_dtype,
            cardinality=cardinality,
            has_negatives=has_negatives,
            sums_to_whole=sums_to_whole,
            is_time=is_time,
            outlier_count=outlier_count,
            correlation_r=corr_r,
            correlation_p=corr_p,
            skewness=skewness,
            dominance_ratio=dominance_ratio,
        )

    def build(self, result: ExecutionResult, plan: Plan) -> list[ChartSpec]:
        """Build renderer-agnostic ChartSpec using rule table and override logic."""
        if not result.data:
            return []

        raw_df = pl.DataFrame(result.data)
        df, x_col, y_cols = _prepare_df_and_axes(raw_df)

        # Compute shape
        shape = self.compute_shape(result)

        # 2. Rule Table matching
        selected_type = None
        rule_triggered = ""
        evidence: dict[str, Any] = {}

        # Outlier counts total
        total_outliers = sum(shape.outlier_count.values())

        if shape.is_time and total_outliers > constants.OUTLIER_MIN:
            # Outliers on timeseries -> anomaly chart
            selected_type = ChartType.ANOMALY
            rule_triggered = "is_time and outlier_count > OUTLIER_MIN"
            evidence = {"is_time": True, "outliers": total_outliers}

        elif shape.is_time:
            # Regularly spaced timeseries -> line chart
            selected_type = ChartType.LINE
            rule_triggered = "is_time"
            evidence = {"is_time": True}

        elif shape.x_dtype == DType.DATE and shape.n_rows >= 2 and shape.n_series >= 1:
            # A date axis is a timeseries even when the spacing is irregular —
            # monthly/quarterly buckets vary in day count, so is_time is False,
            # but it must still draw a line (anomaly when outliers are present)
            # rather than fall through to "no chart".
            if total_outliers > constants.OUTLIER_MIN:
                selected_type = ChartType.ANOMALY
                rule_triggered = "date x-axis with outliers"
                evidence = {"date_axis": True, "outliers": total_outliers}
            else:
                selected_type = ChartType.LINE
                rule_triggered = "date x-axis (timeseries)"
                evidence = {"date_axis": True}

        elif shape.x_dtype == DType.NUMERIC and shape.y_dtype == DType.NUMERIC:
            # Both numeric
            r = shape.correlation_r
            p = shape.correlation_p
            if (
                r is not None
                and p is not None
                and abs(r) >= constants.R_MIN
                and p <= constants.P_MAX
            ):
                selected_type = ChartType.SCATTER
                rule_triggered = "x numeric and y numeric and |r| >= R_MIN and p <= P_MAX"
                evidence = {"r": r, "p": p}
            else:
                # Table fallback: report r, note no significant relationship
                selected_type = None
                rule_triggered = "x numeric and y numeric (non-significant)"
                evidence = {"r": r, "p": p}

        elif shape.x_dtype == DType.CATEGORICAL:
            any_negatives = any(shape.has_negatives.values())
            if (
                shape.cardinality <= constants.DONUT_MAX
                and shape.sums_to_whole
                and not any_negatives
            ):
                selected_type = ChartType.DONUT
                rule_triggered = (
                    "categorical, cardinality <= DONUT_MAX, sums_to_whole, no negatives"
                )
                evidence = {
                    "cardinality": shape.cardinality,
                    "sums_to_whole": True,
                    "has_negatives": False,
                }
            elif shape.cardinality <= constants.BAR_MAX:
                selected_type = ChartType.BAR
                rule_triggered = "categorical, cardinality <= BAR_MAX"
                evidence = {"cardinality": shape.cardinality}
            else:
                # Truncate to top N categories, then render bar
                selected_type = ChartType.BAR
                rule_triggered = "categorical, cardinality > BAR_MAX (top N slice)"
                evidence = {"cardinality": shape.cardinality, "top_n": constants.TOP_N_LIMIT}

        # 3. Apply Override Protocol
        override_spec = None
        if plan.chart_preference and selected_type and plan.chart_preference != selected_type:
            # Shape wins over the requested preference — record the override.
            override_spec = ChartOverride(
                requested=plan.chart_preference.value,
                selected=selected_type.value,
                rule=rule_triggered,
                shape_evidence=evidence,
            )

        # 4. Assemble spec.
        # "No chart" is a real outcome (e.g. a non-significant numeric pair):
        # there is no table ChartType, so a table fallback is simply no chart —
        # an empty ChartSpec list, leaving the DashboardSpec's KPI strip to stand.
        spec_type = selected_type if selected_type else ChartType.BAR
        if not selected_type:
            return []

        # If cardinality > BAR_MAX, slice top N
        chart_df = df
        more_count = 0
        if rule_triggered == "categorical, cardinality > BAR_MAX (top N slice)" and y_cols:
            sort_col = y_cols[0]
            sorted_df = df.sort(sort_col, descending=True)
            chart_df = sorted_df.head(constants.TOP_N_LIMIT)
            more_count = len(df) - constants.TOP_N_LIMIT

        data_rows = chart_df.to_dicts()

        # Build series
        series_specs = []
        for col in y_cols:
            series_specs.append(SeriesSpec(name=col, column=col, values=chart_df[col].to_list()))

        # Build outliers annotations
        annotations = []
        if selected_type == ChartType.ANOMALY:
            for col in y_cols:
                col_data = df[col].drop_nulls()
                if not col_data.is_empty():
                    q1 = col_data.quantile(0.25)
                    q3 = col_data.quantile(0.75)
                    if q1 is not None and q3 is not None:
                        iqr = q3 - q1
                        lower = q1 - 1.5 * iqr
                        upper = q3 + 1.5 * iqr
                    # Highlight anomaly regions/markers
                    annotations.append(
                        AnnotationSpec(
                            label=f"{col} Lower bound",
                            annotation_type="line",
                            value=lower,
                            axis="y",
                        )
                    )
                    annotations.append(
                        AnnotationSpec(
                            label=f"{col} Upper bound",
                            annotation_type="line",
                            value=upper,
                            axis="y",
                        )
                    )

        # Donut center shows the whole; the backend owns every number, so the
        # total is computed here and embedded for the frontend to format.
        chart_metadata: dict[str, Any] = (
            {"more_count": more_count, "rule": rule_triggered}
            if more_count > 0
            else {"rule": rule_triggered}
        )
        if spec_type == ChartType.DONUT and y_cols:
            donut_total = chart_df[y_cols[0]].drop_nulls().sum()
            if donut_total is not None:
                chart_metadata["total"] = round(float(donut_total), 2)

        spec = ChartSpec(
            chart_type=spec_type,
            title=plan.title or "Data Analysis Chart",
            x_axis=AxisSpec(
                label=x_col or "X Axis", column=x_col or "", dtype=str(shape.x_dtype.value)
            ),
            y_axis=AxisSpec(
                label=y_cols[0] if y_cols else "Y Axis",
                column=y_cols[0] if y_cols else "",
                dtype=str(shape.y_dtype.value),
            ),
            series=series_specs,
            data_rows=data_rows,
            annotations=annotations,
            source_columns=result.source_columns,
            chart_id=f"chart_{result.step_id or 0}",
            override=override_spec,
            metadata=chart_metadata,
        )

        return [spec]

    def build_dashboard(self, result: ExecutionResult, plan: Plan) -> DashboardSpec:
        """Assemble DashboardSpec containing ChartSpecs, KPI strip, and summary."""
        # Check cache
        cache_key = None
        if self._cache is not None:
            # Create a simple hash key
            import hashlib

            plan_json = plan.model_dump_json()
            result_json = result.model_dump_json()
            h = hashlib.sha256(plan_json.encode() + result_json.encode()).hexdigest()
            cache_key = f"dash_{h}"
            cached_dash = self._cache.get(cache_key)
            if cached_dash:
                return DashboardSpec.model_validate(cached_dash)

        # A distribution result is a stats row, not a chartable series: present
        # it as a five-number-summary KPI strip.
        if result.data and {"min", "max", "median", "outliers"}.issubset(result.data[0].keys()):
            row = result.data[0]
            dist_kpis: list[KPISpec] = []
            for label, key in (
                ("Min", "min"),
                ("Median", "median"),
                ("Mean", "mean"),
                ("Max", "max"),
                ("Std Dev", "std"),
                ("Outliers", "outliers"),
            ):
                value = row.get(key)
                if value is None:
                    continue
                dist_kpis.append(
                    KPISpec(
                        label=label,
                        value=round(float(value), 2) if isinstance(value, (int, float)) else value,
                    )
                )
            dash = DashboardSpec(
                charts=[],
                kpis=dist_kpis,
                summary=plan.explanation or "",
                title=plan.title or "Distribution",
            )
            if self._cache is not None and cache_key:
                self._cache.set(cache_key, dash.model_dump())
            return dash

        charts = self.build(result, plan)

        # Build KPIs (KPI strip)
        kpis = []
        df = pl.DataFrame(result.data) if result.data else None
        if df is not None and not df.is_empty():
            # Add total row count as KPI
            kpis.append(KPISpec(label="Total Rows", value=len(df)))

            # Find any numeric columns and add their sum/mean as KPIs
            numeric_cols = [
                col for col in df.columns if _map_pl_dtype(df[col].dtype) == DType.NUMERIC
            ]
            for col in numeric_cols[:2]:  # Limit to first 2 numeric columns
                col_data = df[col].drop_nulls()
                if not col_data.is_empty():
                    col_mean = col_data.mean()
                    col_max = col_data.max()
                    if isinstance(col_mean, (int, float)) and isinstance(col_max, (int, float)):
                        kpis.append(KPISpec(label=f"Avg {col}", value=round(float(col_mean), 2)))
                        kpis.append(KPISpec(label=f"Max {col}", value=round(float(col_max), 2)))

        summary = plan.explanation or "Dashboard summary representing the analytical steps."

        dash = DashboardSpec(
            charts=charts, kpis=kpis, summary=summary, title=plan.title or "Data Analysis Dashboard"
        )

        if self._cache is not None and cache_key:
            self._cache.set(cache_key, dash.model_dump())

        return dash
