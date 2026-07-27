/*
 * Pure adapter: ChartSpec (renderer-agnostic, values embedded) -> Recharts
 * props. No computation — it maps and formats only. Series colors come from the
 * token ramp as CSS variables, so no hex ever lives outside tokens.css.
 */

import type { ChartSpec } from '../../types';

// References into the Okabe-Ito ramp defined in tokens.css.
export const SERIES_VARS = [
  'var(--series-1)',
  'var(--series-2)',
  'var(--series-3)',
  'var(--series-4)',
  'var(--series-5)',
  'var(--series-6)',
] as const;

export interface SeriesConfig {
  name: string;
  dataKey: string;
  color: string;
}

export interface RechartsConfig {
  chartType: ChartSpec['chart_type'];
  data: Record<string, unknown>[];
  xAxisKey: string;
  xAxisLabel: string;
  yAxisKey: string;
  yAxisLabel: string;
  series: SeriesConfig[];
  annotations: ChartSpec['annotations'];
  title: string;
  /** Donut center total, when the shape is a donut. */
  total: number | null;
  overrideNote: string | null;
}

export function seriesColor(index: number): string {
  return SERIES_VARS[index % SERIES_VARS.length];
}

export function adaptChartSpec(spec: ChartSpec): RechartsConfig {
  const series: SeriesConfig[] = (spec.series ?? []).map((s, idx) => ({
    name: s.name,
    dataKey: s.column,
    color: s.color ?? seriesColor(idx),
  }));

  const data = spec.data_rows ?? [];
  // Donut center total is computed by the backend and embedded in metadata —
  // the frontend never aggregates (Rule 4), it only reads and formats.
  const metaTotal = (spec.metadata as { total?: unknown })?.total;
  const total = typeof metaTotal === 'number' ? metaTotal : null;

  const overrideNote = spec.override
    ? `Shown as ${spec.override.selected} (you asked for ${spec.override.requested}); the data's shape fit ${spec.override.selected} better.`
    : null;

  return {
    chartType: spec.chart_type,
    data,
    xAxisKey: spec.x_axis?.column ?? '',
    xAxisLabel: spec.x_axis?.label ?? '',
    yAxisKey: spec.y_axis?.column ?? '',
    yAxisLabel: spec.y_axis?.label ?? '',
    series,
    annotations: spec.annotations ?? [],
    title: spec.title ?? '',
    total,
    overrideNote,
  };
}
