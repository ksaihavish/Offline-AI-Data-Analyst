/* One assistant turn: reply text, a meta row, inline chart thumbnails, and
 * (for clarifying turns) quick-reply chips. Clicking pins the turn's charts. */

import { useState } from 'react';

import { getProvenance } from '../services/api';
import type { AssistantTurn } from '../hooks/useChat';
import type { NumberProvenance } from '../types';

function ProvenancePopover({ turnId }: { turnId: string }) {
  const [open, setOpen] = useState(false);
  const [prov, setProv] = useState<NumberProvenance | null>(null);

  const toggle = async () => {
    const next = !open;
    setOpen(next);
    if (next && !prov) {
      try {
        const res = await getProvenance(turnId);
        setProv(res.provenance);
      } catch {
        /* leave popover empty on failure */
      }
    }
  };

  return (
    <span style={{ position: 'relative' }}>
      <button
        className="prov-icon"
        onClick={toggle}
        title="How this was computed"
        aria-label="Show provenance"
      >
        ⓘ
      </button>
      {open && prov && (
        <dl className="popover" role="dialog" aria-label="Provenance">
          <dt>operation</dt>
          <dd>{prov.operation ?? '—'}</dd>
          <dt>columns</dt>
          <dd>{prov.source_columns.join(', ') || '—'}</dd>
          {prov.aggregations_applied.length > 0 && (
            <>
              <dt>aggregations</dt>
              <dd>{prov.aggregations_applied.join(', ')}</dd>
            </>
          )}
          <dt>rows</dt>
          <dd className="num">{prov.row_count}</dd>
        </dl>
      )}
    </span>
  );
}

interface Props {
  turn: AssistantTurn;
  pinned: boolean;
  onPin: () => void;
  onQuickReply: (text: string) => void;
}

export function BotTurn({ turn, pinned, onPin, onQuickReply }: Props) {
  const charts = turn.dashboard?.charts ?? [];
  const cached = turn.trace?.cache_hit;

  return (
    <div className="turn turn--assistant">
      <div
        className={`bubble bubble--assistant bubble--clickable${pinned ? ' bubble--pinned' : ''}`}
        onClick={onPin}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => e.key === 'Enter' && onPin()}
      >
        {turn.message}
      </div>

      <div className="meta-row">
        <span className="chip-intent">{turn.intentClass.replace('_', ' ')}</span>
        {turn.resolvedReference && (
          <span title={`interpreting: ${turn.resolvedReference}`}>interpreting ⌄</span>
        )}
        {cached && <span title="Served from cache, 0 model calls">cached</span>}
        {turn.turnId && (turn.dashboard || turn.droppedRefs.length > 0) && (
          <ProvenancePopover turnId={turn.turnId} />
        )}
      </div>

      {charts.length > 0 && (
        <div className="thumbs">
          {charts.map((c) => (
            <button key={c.chart_id} className="thumb" onClick={onPin}>
              {c.chart_type} · {c.title}
            </button>
          ))}
        </div>
      )}

      {turn.quickReplies.length > 0 && (
        <div className="quick-replies">
          {turn.quickReplies.map((q) => (
            <button key={q} className="chip-reply" onClick={() => onQuickReply(q)}>
              {q}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
