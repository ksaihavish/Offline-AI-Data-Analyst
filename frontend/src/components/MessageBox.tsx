/* Active-state strip + the always-focused message box. */

import { useEffect, useRef, useState } from 'react';

import type { ActiveFilter } from '../types';

interface Props {
  datasetName: string;
  activeFilters: ActiveFilter[];
  busy: boolean;
  modelOffline: boolean;
  onSend: (text: string) => void;
  onDismissFilter: (liftMessage: string) => void;
}

export function MessageBox({
  datasetName,
  activeFilters,
  busy,
  modelOffline,
  onSend,
  onDismissFilter,
}: Props) {
  const [text, setText] = useState('');
  const ref = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    if (!busy) ref.current?.focus();
  }, [busy]);

  const submit = () => {
    if (busy || !text.trim()) return;
    onSend(text);
    setText('');
  };

  const disabledReason = busy
    ? 'Working on the previous turn…'
    : !text.trim()
      ? 'Type a question first'
      : '';

  return (
    <div className="composer">
      <div className="active-strip">
        <span className="dataset-name">{datasetName}</span>
        {activeFilters.map((f) => (
          <span key={f.label} className="filter-chip">
            {f.label}
            <button
              onClick={() => onDismissFilter(f.lift_message)}
              aria-label={`Remove ${f.label}`}
              title={`Remove: ${f.label}`}
            >
              ×
            </button>
          </span>
        ))}
        {modelOffline && <span className="filter-chip">model offline — meta only</span>}
      </div>

      <div className="message-box">
        <textarea
          ref={ref}
          value={text}
          rows={2}
          placeholder="Ask about your data…"
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault();
              submit();
            } else if (e.key === 'Escape') {
              setText('');
            }
          }}
        />
        <button
          className="btn"
          onClick={submit}
          disabled={busy || !text.trim()}
          title={disabledReason}
        >
          {busy ? 'Working…' : 'Send'}
        </button>
      </div>
    </div>
  );
}
