/*
 * Pure number formatting. The frontend NEVER computes, derives, or aggregates
 * a value — these helpers only format numbers the backend already computed.
 */

const MAX_DECIMALS = 2;

/** Thousands separators, at most 2 decimals, tabular-friendly. */
export function formatNumber(value: number | string | null | undefined): string {
  if (value === null || value === undefined || value === '') return '—';
  const n = typeof value === 'string' ? Number(value) : value;
  if (typeof n !== 'number' || Number.isNaN(n)) return String(value);
  const decimals = Number.isInteger(n) ? 0 : MAX_DECIMALS;
  return n.toLocaleString(undefined, {
    minimumFractionDigits: 0,
    maximumFractionDigits: decimals,
  });
}

/** Signed delta with at most 2 decimals; direction handled by the caller. */
export function formatDelta(change: number | null | undefined): string | null {
  if (change === null || change === undefined || Number.isNaN(change)) return null;
  const arrow = change > 0 ? '▲' : change < 0 ? '▼' : '→';
  return `${arrow} ${formatNumber(Math.abs(change))}`;
}

export function deltaDirection(change: number | null | undefined): 'up' | 'down' | 'flat' {
  if (!change) return 'flat';
  return change > 0 ? 'up' : 'down';
}
