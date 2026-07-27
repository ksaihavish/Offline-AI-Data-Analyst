/*
 * Conversation state machine. Consumes the SSE stream and exposes the turns,
 * the live pending bubble, the pinned turn, and the active filters. It formats
 * and arranges data the backend produced — it never computes a value.
 */

import { useCallback, useEffect, useState } from 'react';

import { streamMessage } from '../services/api';
import type {
  ActiveFilter,
  ConversationInfo,
  DashboardSpec,
  DroppedRef,
  TurnTrace,
} from '../types';

export interface UserTurn {
  kind: 'user';
  message: string;
}

export interface AssistantTurn {
  kind: 'assistant';
  turnId: string | null;
  message: string;
  intentClass: string;
  resolvedReference: string | null;
  droppedRefs: DroppedRef[];
  dashboard: DashboardSpec | null;
  trace: TurnTrace | null;
  quickReplies: string[];
}

export type UITurn = UserTurn | AssistantTurn;

export interface Pending {
  stages: string[];
  reply: string;
}

const STAGE_LABELS = ['profiling', 'planning', 'computing', 'writing'];

function deriveQuickReplies(text: string): string[] {
  // Clarifying questions phrase options as "... A or B?" — offer both as chips.
  const match = text.match(/\b([\w\s]+?)\s+or\s+([\w\s]+?)[?.]/i);
  if (!match) return [];
  return [match[1].trim(), match[2].trim()].filter((s) => s.length > 0 && s.length < 60);
}

export function useChat(conversation: ConversationInfo | null) {
  const [turns, setTurns] = useState<UITurn[]>([]);
  const [pending, setPending] = useState<Pending | null>(null);
  const [pinnedTurnId, setPinnedTurnId] = useState<string | null>(null);
  const [activeFilters, setActiveFilters] = useState<ActiveFilter[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    setTurns([]);
    setPending(null);
    setPinnedTurnId(null);
    setActiveFilters([]);
    setError(null);
    setBusy(false);
  }, [conversation?.conversation_id]);

  const send = useCallback(
    async (text: string) => {
      const trimmed = text.trim();
      if (!conversation || busy || !trimmed) return;

      setError(null);
      setBusy(true);
      setTurns((prev) => [...prev, { kind: 'user', message: trimmed }]);
      setPending({ stages: [], reply: '' });

      const acc = {
        stages: [] as string[],
        reply: '',
        charts: null as Extract<import('../types').SseEvent, { event: 'charts' }>['data'] | null,
        trace: null as TurnTrace | null,
        error: null as string | null,
      };

      try {
        await streamMessage(conversation.conversation_id, trimmed, (e) => {
          switch (e.event) {
            case 'stage':
              acc.stages.push(e.data.stage);
              setPending({ stages: [...acc.stages], reply: acc.reply });
              break;
            case 'reply':
              acc.reply += e.data.text;
              setPending({ stages: [...acc.stages], reply: acc.reply });
              break;
            case 'charts':
              acc.charts = e.data;
              break;
            case 'trace':
              acc.trace = e.data;
              break;
            case 'error':
              acc.error = e.data.message;
              break;
            case 'done':
              break;
          }
        });
      } catch (err) {
        acc.error = err instanceof Error ? err.message : 'The turn failed.';
      }

      if (acc.error) {
        setError(acc.error);
        setPending(null);
        setBusy(false);
        return;
      }

      const c = acc.charts;
      const assistant: AssistantTurn = {
        kind: 'assistant',
        turnId: c?.turn_id ?? null,
        message: acc.reply,
        intentClass: c?.intent_class ?? 'unknown',
        resolvedReference: c?.resolved_reference ?? null,
        droppedRefs: c?.dropped_refs ?? [],
        dashboard: c?.dashboard ?? null,
        trace: acc.trace,
        quickReplies:
          c?.suggestions && c.suggestions.length > 0
            ? c.suggestions
            : c?.intent_class === 'clarification'
              ? deriveQuickReplies(acc.reply)
              : [],
      };

      setTurns((prev) => [...prev, assistant]);
      if (c?.active_filters) setActiveFilters(c.active_filters);
      // Do NOT auto-swap the panel — the overview stays until the user clicks a
      // bot turn (or its chart thumbnail) to pin it, and clicking again returns.
      setPending(null);
      setBusy(false);
    },
    [conversation, busy],
  );

  const pinnedTurn =
    (turns.find(
      (t) => t.kind === 'assistant' && t.turnId === pinnedTurnId,
    ) as AssistantTurn | undefined) ?? null;

  return {
    turns,
    pending,
    pinnedTurnId,
    pinnedTurn,
    pinTurn: (id: string | null) => setPinnedTurnId((prev) => (prev === id ? null : id)),
    activeFilters,
    error,
    busy,
    send,
    stageLabels: STAGE_LABELS,
  };
}
