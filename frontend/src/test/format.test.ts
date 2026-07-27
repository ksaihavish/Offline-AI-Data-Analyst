import { describe, expect, it } from 'vitest';

import { deltaDirection, formatDelta, formatNumber } from '../charts/format';

describe('formatNumber', () => {
  it('adds thousands separators', () => {
    expect(formatNumber(1234567)).toBe((1234567).toLocaleString());
  });
  it('caps decimals at 2', () => {
    expect(formatNumber(3.14159)).toBe((3.14).toLocaleString(undefined, { maximumFractionDigits: 2 }));
  });
  it('renders an em dash for nullish values', () => {
    expect(formatNumber(null)).toBe('—');
    expect(formatNumber(undefined)).toBe('—');
  });
  it('never invents a value from a non-number string', () => {
    expect(formatNumber('N/A')).toBe('N/A');
  });
});

describe('formatDelta', () => {
  it('marks direction with an arrow', () => {
    expect(formatDelta(5)?.startsWith('▲')).toBe(true);
    expect(formatDelta(-5)?.startsWith('▼')).toBe(true);
    expect(formatDelta(null)).toBeNull();
  });
  it('classifies direction', () => {
    expect(deltaDirection(2)).toBe('up');
    expect(deltaDirection(-2)).toBe('down');
    expect(deltaDirection(0)).toBe('flat');
  });
});
