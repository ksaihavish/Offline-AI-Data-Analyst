/* Renders a ChartSpec through the pure adapter. Formatting only — no maths. */

import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

import { adaptChartSpec, seriesColor } from '../charts/adapters/recharts';
import { formatNumber } from '../charts/format';
import type { ChartSpec } from '../types';

const GRID = 'var(--chart-gridline)';
const AXIS = 'var(--chart-axis)';
const axisTick = { fill: 'var(--color-text-muted)', fontSize: 11 };

function tooltipFormatter(value: unknown): string {
  return formatNumber(value as number);
}

export function ChartView({ spec }: { spec: ChartSpec }) {
  const cfg = adaptChartSpec(spec);
  const common = { data: cfg.data, margin: { top: 8, right: 16, bottom: 8, left: 8 } };

  let chart: JSX.Element;
  switch (cfg.chartType) {
    case 'line':
    case 'anomaly':
      chart = (
        <LineChart {...common}>
          <CartesianGrid stroke={GRID} vertical={false} />
          <XAxis dataKey={cfg.xAxisKey} tick={axisTick} stroke={AXIS} />
          <YAxis tick={axisTick} stroke={AXIS} width={56} />
          <Tooltip formatter={tooltipFormatter} />
          {cfg.series.map((s) => (
            <Line
              key={s.dataKey}
              type="monotone"
              dataKey={s.dataKey}
              name={s.name}
              stroke={s.color}
              dot={false}
              strokeWidth={2}
              isAnimationActive={false}
            />
          ))}
          {cfg.annotations.map((a, i) =>
            typeof a.value === 'number' ? (
              <ReferenceLine key={i} y={a.value} stroke={AXIS} strokeDasharray="4 4" />
            ) : null,
          )}
          {cfg.series.length > 1 && <Legend />}
        </LineChart>
      );
      break;
    case 'scatter':
      chart = (
        <ScatterChart {...common}>
          <CartesianGrid stroke={GRID} />
          <XAxis dataKey={cfg.xAxisKey} tick={axisTick} stroke={AXIS} name={cfg.xAxisLabel} />
          <YAxis dataKey={cfg.yAxisKey} tick={axisTick} stroke={AXIS} width={56} name={cfg.yAxisLabel} />
          <Tooltip formatter={tooltipFormatter} cursor={{ strokeDasharray: '3 3' }} />
          <Scatter data={cfg.data} fill={seriesColor(0)} isAnimationActive={false} />
        </ScatterChart>
      );
      break;
    case 'donut':
      chart = (
        <PieChart {...common}>
          <Pie
            data={cfg.data}
            dataKey={cfg.series[0]?.dataKey ?? 'value'}
            nameKey={cfg.xAxisKey}
            innerRadius="58%"
            outerRadius="80%"
            paddingAngle={1}
            isAnimationActive={false}
          >
            {cfg.data.map((_, i) => (
              <Cell key={i} fill={seriesColor(i)} />
            ))}
          </Pie>
          <Tooltip formatter={tooltipFormatter} />
          {cfg.total != null && (
            <text
              x="50%"
              y="50%"
              textAnchor="middle"
              dominantBaseline="middle"
              style={{ fontFamily: 'var(--font-mono)', fontSize: 20, fill: 'var(--color-text)' }}
            >
              {formatNumber(cfg.total)}
            </text>
          )}
        </PieChart>
      );
      break;
    case 'bar':
    default:
      chart = (
        <BarChart {...common}>
          <CartesianGrid stroke={GRID} vertical={false} />
          <XAxis dataKey={cfg.xAxisKey} tick={axisTick} stroke={AXIS} />
          <YAxis tick={axisTick} stroke={AXIS} width={56} />
          <Tooltip formatter={tooltipFormatter} cursor={{ fill: 'var(--color-surface-alt)' }} />
          {cfg.series.map((s, i) => (
            <Bar key={s.dataKey} dataKey={s.dataKey} name={s.name} fill={seriesColor(i)} isAnimationActive={false} />
          ))}
          {cfg.series.length > 1 && <Legend />}
        </BarChart>
      );
  }

  return (
    <div className="chart-card">
      <h3>{cfg.title}</h3>
      <ResponsiveContainer width="100%" height={260}>
        {chart}
      </ResponsiveContainer>
      {cfg.overrideNote && <p className="chart-note">{cfg.overrideNote}</p>}
    </div>
  );
}
