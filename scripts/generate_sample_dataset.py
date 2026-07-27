#!/usr/bin/env python3
"""Generate the sample dataset used by the empty state and the limits tests.

Deterministic: a fixed seed means the same rows on every machine, so the
profile, the plans and the cache keys derived from it are reproducible
(Rule 7).

The schema is deliberately adversarial. Every column exists to drive a
specific branch of the pipeline:

    order_date       regular daily temporal axis  -> is_time, LINE / ANOMALY
    region, channel  low-cardinality categorical  -> BAR
    share_of_month   shares summing to 100        -> DONUT
    sku              ~5k distinct                 -> above BAR_MAX, top-N slice
    revenue          heavy tail + injected spikes -> outliers, ANOMALY
    cost             correlated with revenue      -> |r| >= R_MIN, SCATTER
    margin           genuinely negative values    -> suppresses DONUT
    customer_rating  ~15% nulls                   -> null_ratio path
    notes            free text                    -> FREE_TEXT, never charted
    legacy_flag      100% null                    -> all_null_columns path

Usage:
    python scripts/generate_sample_dataset.py             # 1,000,000 rows
    python scripts/generate_sample_dataset.py --rows 5000 # small, for the UI
"""

from __future__ import annotations

import argparse
import random
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from backend.config.constants import DATASET_DIR

SEED = 20240717
DEFAULT_ROWS = 1_000_000
SAMPLE_FILE_NAME = "sample_sales.csv"

REGIONS = ["North", "South", "East", "West"]
CHANNELS = ["Online", "Retail", "Wholesale"]
# Non-ASCII on purpose: encoding bugs must surface here, not in front of a user.
PRODUCTS = ["Widget", "Gadget", "Gizmo", "Doohickey", "Thingamajig", "Café Grinder", "Über Dock"]
NOTES = [
    "delivered on time",
    "customer requested gift wrap",
    "backordered, shipped late",
    "",
    "returned — wrong size",
]

OUTLIER_EVERY = 9_973  # prime: spikes never align with a weekly/monthly cycle
NULL_RATING_EVERY = 7
SKU_COUNT = 5_000


def build_frame(n_rows: int) -> pl.DataFrame:
    """Build the sample frame deterministically."""
    rng = random.Random(SEED)
    start = date(2022, 1, 1)

    order_date: list[date] = []
    region: list[str] = []
    channel: list[str] = []
    product: list[str] = []
    sku: list[str] = []
    units: list[int] = []
    unit_price: list[float] = []
    revenue: list[float] = []
    cost: list[float] = []
    margin: list[float] = []
    share_of_month: list[float] = []
    rating: list[float | None] = []
    notes: list[str] = []

    for i in range(n_rows):
        # One row per day per slot keeps the date axis regularly spaced.
        order_date.append(start + timedelta(days=i // 32))
        region.append(REGIONS[i % len(REGIONS)])
        channel.append(CHANNELS[i % len(CHANNELS)])
        product.append(PRODUCTS[i % len(PRODUCTS)])
        sku.append(f"SKU-{i % SKU_COUNT:05d}")

        qty = rng.randint(1, 40)
        price = round(rng.uniform(5.0, 250.0), 2)
        gross = qty * price

        # A rare, extreme spike — the Executor must find these, not the LLM.
        if i % OUTLIER_EVERY == 0:
            gross *= rng.uniform(25.0, 60.0)

        # Cost tracks revenue closely enough to clear R_MIN, with real noise.
        row_cost = round(gross * rng.uniform(0.55, 0.75), 2)

        units.append(qty)
        unit_price.append(price)
        revenue.append(round(gross, 2))
        cost.append(row_cost)
        margin.append(round(gross - row_cost, 2))
        # Four regions per cycle, each holding a fixed share of 100.
        share_of_month.append([40.0, 30.0, 20.0, 10.0][i % 4])
        rating.append(None if i % NULL_RATING_EVERY == 0 else round(rng.uniform(1.0, 5.0), 1))
        notes.append(NOTES[i % len(NOTES)])

    return pl.DataFrame(
        {
            "order_date": order_date,
            "region": region,
            "channel": channel,
            "product": product,
            "sku": sku,
            "units": units,
            "unit_price": unit_price,
            "revenue": revenue,
            "cost": cost,
            "margin": margin,
            "share_of_month": share_of_month,
            "customer_rating": rating,
            "notes": notes,
            "legacy_flag": [None] * n_rows,
        },
        schema_overrides={"legacy_flag": pl.String},
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate the sample dataset.")
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    parser.add_argument("--out", type=Path, default=DATASET_DIR / SAMPLE_FILE_NAME)
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame = build_frame(args.rows)
    frame.write_csv(args.out)

    size_mb = args.out.stat().st_size / (1024 * 1024)
    print(f"Wrote {frame.height:,} rows x {frame.width} cols -> {args.out} ({size_mb:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
