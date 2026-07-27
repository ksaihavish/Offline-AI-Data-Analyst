import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';

const SRC = join(__dirname, '..');
const HEX = /#[0-9a-fA-F]{3,8}\b/;

function walk(dir: string): string[] {
  return readdirSync(dir).flatMap((entry) => {
    const full = join(dir, entry);
    if (statSync(full).isDirectory()) return walk(full);
    return /\.(css|ts|tsx)$/.test(entry) ? [full] : [];
  });
}

describe('design tokens', () => {
  it('confines hex colors to tokens.css', () => {
    const offenders = walk(SRC).filter(
      (f) => !f.endsWith('tokens.css') && HEX.test(readFileSync(f, 'utf-8')),
    );
    expect(offenders).toEqual([]);
  });
});
