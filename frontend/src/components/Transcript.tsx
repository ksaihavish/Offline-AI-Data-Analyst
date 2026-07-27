/* The scrolling transcript: user bubbles, bot turns, and the live pending
 * bubble whose stage progress renders inline (never a bare spinner). */

import { useEffect, useRef } from 'react';

import type { Pending, UITurn } from '../hooks/useChat';
import { BotTurn } from './BotTurn';

const STAGE_ORDER = ['profiling', 'planning', 'computing', 'writing'];

function PendingBubble({ pending }: { pending: Pending }) {
  const seen = new Set(pending.stages);
  const latest = pending.stages[pending.stages.length - 1];
  return (
    <div className="turn turn--assistant">
      <div className="bubble bubble--assistant">
        {pending.reply ? (
          <span>
            {pending.reply}
            <span className="caret">▍</span>
          </span>
        ) : (
          <div className="stages" aria-live="polite">
            {STAGE_ORDER.map((s, i) => {
              const state = s === latest ? 'active' : seen.has(s) ? 'done' : '';
              return (
                <span key={s}>
                  <span className={`stage${state ? ` stage--${state}` : ''}`}>{s}</span>
                  {i < STAGE_ORDER.length - 1 && <span className="stage-sep"> → </span>}
                </span>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}

interface Props {
  turns: UITurn[];
  pending: Pending | null;
  pinnedTurnId: string | null;
  onPin: (turnId: string) => void;
  onQuickReply: (text: string) => void;
}

export function Transcript({ turns, pending, pinnedTurnId, onPin, onQuickReply }: Props) {
  const endRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [turns, pending]);

  const empty = turns.length === 0 && !pending;

  return (
    <div className={`transcript${empty ? ' transcript--empty' : ''}`}>
      {empty && (
        <div className="chat-hint">
          <span className="chat-hint-emoji" aria-hidden>
            💬
          </span>
          Ask any question about your dataset!
        </div>
      )}
      {turns.map((turn, i) =>
        turn.kind === 'user' ? (
          <div key={i} className="turn turn--user">
            <div className="bubble bubble--user">{turn.message}</div>
          </div>
        ) : (
          <BotTurn
            key={turn.turnId ?? i}
            turn={turn}
            pinned={turn.turnId != null && turn.turnId === pinnedTurnId}
            onPin={() => turn.turnId && onPin(turn.turnId)}
            onQuickReply={onQuickReply}
          />
        ),
      )}
      {pending && <PendingBubble pending={pending} />}
      <div ref={endRef} />
    </div>
  );
}
