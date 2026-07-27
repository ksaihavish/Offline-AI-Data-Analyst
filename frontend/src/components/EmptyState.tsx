/* Designed empty state: a drop hint + the sample dataset one click away, plus
 * a sheet-picker for multi-sheet workbooks (shown before a sheet is opened). */

import { useState } from 'react';

import type { DatasetInfo } from '../types';

interface EmptyProps {
  busy: boolean;
  onFile: (file: File) => void;
  onSample: () => void;
  error: string | null;
}

export function EmptyState({ busy, onFile, onSample, error }: EmptyProps) {
  const [over, setOver] = useState(false);
  return (
    <div className="state">
      <h2>Drop a dataset to begin</h2>
      <div
        className={`dropzone${over ? ' dropzone--over' : ''}`}
        onDragOver={(e) => {
          e.preventDefault();
          setOver(true);
        }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setOver(false);
          const file = e.dataTransfer.files[0];
          if (file) onFile(file);
        }}
      >
        <p>Drag a CSV, Excel, JSON or Parquet file here</p>
        <label className="btn" aria-disabled={busy}>
          Choose a file
          <input
            type="file"
            hidden
            accept=".csv,.tsv,.txt,.xlsx,.xls,.json,.ndjson,.jsonl,.parquet"
            onChange={(e) => e.target.files?.[0] && onFile(e.target.files[0])}
          />
        </label>
      </div>
      <p className="panel-empty">
        No file handy?{' '}
        <button className="collapsible-toggle" onClick={onSample} disabled={busy}>
          Load the sample sales dataset
        </button>
      </p>
      {error && <p className="banner-error">{error}</p>}
    </div>
  );
}

const ANALYZE_STEPS = ['Uploading', 'Profiling columns', 'Computing statistics', 'Ready'] as const;

export function AnalyzingState({ step }: { step: number }) {
  return (
    <div className="state">
      <h2>Preparing your dataset</h2>
      <div className="analyze-steps">
        {ANALYZE_STEPS.map((label, i) => (
          <div
            key={label}
            className={`analyze-step${i < step ? ' analyze-step--done' : ''}${
              i === step ? ' analyze-step--active' : ''
            }`}
          >
            <span className="analyze-dot" aria-hidden />
            {label}
          </div>
        ))}
      </div>
    </div>
  );
}

interface SheetProps {
  sheets: DatasetInfo[];
  onOpen: (dataset: DatasetInfo) => void;
}

export function SheetPicker({ sheets, onOpen }: SheetProps) {
  const [selected, setSelected] = useState<string>(sheets[0]?.id ?? '');
  const chosen = sheets.find((s) => s.id === selected);
  return (
    <div className="state">
      <h2>Choose a sheet</h2>
      <div className="sheet-picker">
        {sheets.map((s) => (
          <label key={s.id} className="sheet-row">
            <input
              type="radio"
              name="sheet"
              checked={selected === s.id}
              onChange={() => setSelected(s.id)}
            />
            <span>{s.sheet ?? s.name}</span>
            <span className="panel-empty num">
              {s.row_count.toLocaleString()} rows · {s.column_count} cols
            </span>
          </label>
        ))}
      </div>
      <button className="btn" disabled={!chosen} onClick={() => chosen && onOpen(chosen)}>
        Open sheet
      </button>
    </div>
  );
}
