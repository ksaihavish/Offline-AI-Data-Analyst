import { describe, expect, it } from 'vitest';

import { adaptChartSpec, seriesColor, SERIES_VARS } from '../charts/adapters/recharts';
import type { ChartSpec } from '../types';

function spec(overrides: Partial<ChartSpec> = {}): ChartSpec {
  return {
    chart_type: 'bar',
    title: 'Revenue by region',
    x_axis: { label: 'Region', column: 'region', dtype: 'categorical' },
    y_axis: { label: 'Revenue', column: 'revenue', dtype: 'numeric' },
    series: [{ name: 'revenue', column: 'revenue', values: [1, 2], color: null }],
    data_rows: [
      { region: 'North', revenue: 10 },
      { region: 'South', revenue: 20 },
    ],
    annotations: [],
    source_columns: ['region', 'revenue'],
    chart_id: 'chart_0',
    override: null,
    metadata: {},
    ...overrides,
  };
}

describe('adaptChartSpec', () => {
  it('maps axes and data straight through', () => {
    const cfg = adaptChartSpec(spec());
    expect(cfg.xAxisKey).toBe('region');
    expect(cfg.yAxisKey).toBe('revenue');
    expect(cfg.data).toHaveLength(2);
  });

  it('assigns token-ramp colors from the palette, never hex', () => {
    const cfg = adaptChartSpec(spec());
    expect(cfg.series[0].color).toBe(SERIES_VARS[0]);
    expect(cfg.series[0].color).toContain('var(--series-');
    expect(seriesColor(6)).toBe(SERIES_VARS[0]); // wraps
  });

  it('reads the donut total from backend metadata, never computes it', () => {
    const withTotal = adaptChartSpec(spec({ chart_type: 'donut', metadata: { total: 30 } }));
    expect(withTotal.total).toBe(30);
    const withoutTotal = adaptChartSpec(spec({ chart_type: 'donut', metadata: {} }));
    expect(withoutTotal.total).toBeNull();
  });

  it('surfaces an override note when the shape overrode the request', () => {
    const cfg = adaptChartSpec(
      spec({ override: { requested: 'donut', selected: 'bar', rule: 'r', shape_evidence: {} } }),
    );
    expect(cfg.overrideNote).toContain('bar');
  });
});
