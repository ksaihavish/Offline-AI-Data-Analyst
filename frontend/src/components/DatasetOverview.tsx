/* Structured, at-a-glance profile of the loaded dataset — a header of dataset
 * stats, clickable starter questions, and one aligned table per column type.
 * Every number comes from the backend profile; this only arranges and formats. */

import { formatNumber } from '../charts/format';
import type { ColumnProfile, DatasetProfile } from '../types';

function starterQuestions(profile: DatasetProfile): string[] {
  const cols = Object.values(profile.columns);
  const nums = cols.filter((c) => c.dtype === 'numeric').map((c) => c.name);
  const cats = cols.filter((c) => c.dtype === 'categorical').map((c) => c.name);
  const dates = cols.filter((c) => c.dtype === 'date').map((c) => c.name);
  const s: string[] = [];
  if (nums[0] && cats[0]) s.push(`Average ${nums[0]} by ${cats[0]}`);
  if (nums[0] && dates[0]) s.push(`${nums[0]} over time`);
  if (nums.length >= 2) s.push(`Correlation between ${nums[0]} and ${nums[1]}`);
  if (nums[0]) s.push(`Distribution and outliers of ${nums[0]}`);
  return s.slice(0, 4);
}

function Summary({ col }: { col: ColumnProfile }) {
  if (col.dtype === 'numeric') {
    const range =
      col.min_value != null && col.max_value != null
        ? `${formatNumber(col.min_value)} – ${formatNumber(col.max_value)}`
        : null;
    return (
      <span className="ov-line">
        <span className="ov-pair">
          <span className="ov-k">avg</span>
          <span className="num ov-strong">{col.mean != null ? formatNumber(col.mean) : '—'}</span>
        </span>
        {range && <span className="ov-dim num">{range}</span>}
        {col.outlier_count > 0 && (
          <span className="ov-flag num">{formatNumber(col.outlier_count)} outliers</span>
        )}
      </span>
    );
  }
  if (col.dtype === 'categorical') {
    return (
      <span className="ov-line">
        <span className="ov-dim num">{formatNumber(col.unique_count)} unique</span>
        <span className="ov-pills">
          {(col.top_values ?? []).slice(0, 3).map((v) => (
            <span key={v} className="ov-pill">
              {v}
            </span>
          ))}
        </span>
      </span>
    );
  }
  if (col.dtype === 'date') return <span className="ov-dim">time column</span>;
  return <span className="ov-dim num">{formatNumber(col.unique_count)} unique values</span>;
}

export function DatasetOverview({
  profile,
  onAsk,
}: {
  profile: DatasetProfile;
  onAsk: (q: string) => void;
}) {
  const columns = Object.values(profile.columns);
  const withMissing = columns.filter((c) => c.null_ratio > 0).length;
  const questions = starterQuestions(profile);

  const groups: { label: string; cols: ColumnProfile[] }[] = [
    { label: 'Numeric', cols: columns.filter((c) => c.dtype === 'numeric') },
    { label: 'Categorical', cols: columns.filter((c) => c.dtype === 'categorical') },
    { label: 'Date / time', cols: columns.filter((c) => c.dtype === 'date') },
    {
      label: 'Other',
      cols: columns.filter((c) => !['numeric', 'categorical', 'date'].includes(c.dtype)),
    },
  ].filter((g) => g.cols.length > 0);

  return (
    <div className="ov">
      <h2 className="panel-title">Dataset overview</h2>

      <div className="ov-stats">
        <div className="ov-stat">
          <span className="ov-stat-val num">{formatNumber(profile.row_count)}</span>
          <span className="ov-stat-key">rows</span>
        </div>
        <div className="ov-stat">
          <span className="ov-stat-val num">{formatNumber(profile.column_count)}</span>
          <span className="ov-stat-key">columns</span>
        </div>
        <div className="ov-stat">
          <span className="ov-stat-val num">{formatNumber(withMissing)}</span>
          <span className="ov-stat-key">with missing</span>
        </div>
      </div>

      {questions.length > 0 && (
        <div className="ov-section">
          <div className="ov-section-label">Try asking</div>
          <div className="quick-replies">
            {questions.map((q) => (
              <button key={q} className="chip-reply" onClick={() => onAsk(q)}>
                {q}
              </button>
            ))}
          </div>
        </div>
      )}

      {groups.map((g) => (
        <div key={g.label} className="ov-section">
          <div className="ov-section-label">
            {g.label} <span className="ov-count">{g.cols.length}</span>
          </div>
          <table className="ov-table">
            <tbody>
              {g.cols.map((col) => (
                <tr key={col.name}>
                  <td className="ov-name" title={col.name}>
                    {col.name}
                  </td>
                  <td className="ov-summary">
                    <Summary col={col} />
                  </td>
                  <td className="ov-missing num">
                    {col.null_ratio > 0 ? `${Math.round(col.null_ratio * 100)}%` : ''}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ))}
    </div>
  );
}
