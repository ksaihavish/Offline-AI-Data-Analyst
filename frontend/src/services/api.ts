/* REST + SSE client. The frontend only formats data — it never computes. */

import type {
  ConversationInfo,
  DatasetListResponse,
  DatasetProfile,
  HealthResponse,
  ProvenanceResponse,
  SseEvent,
  TranscriptResponse,
} from '../types';

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let code = 'request_failed';
    let message = res.statusText;
    try {
      const body = await res.json();
      code = body?.error?.code ?? code;
      message = body?.error?.message ?? message;
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(code, message, res.status);
  }
  return res.json() as Promise<T>;
}

export class ApiError extends Error {
  constructor(public code: string, message: string, public status: number) {
    super(message);
  }
}

export async function checkHealth(): Promise<HealthResponse> {
  return json(await fetch('/healthz'));
}

export async function registerUpload(file: File): Promise<DatasetListResponse> {
  const form = new FormData();
  form.append('file', file);
  return json(await fetch('/api/datasets', { method: 'POST', body: form }));
}

export async function registerSample(): Promise<DatasetListResponse> {
  return json(await fetch('/api/datasets/sample', { method: 'POST' }));
}

export async function registerByPath(path: string): Promise<DatasetListResponse> {
  return json(
    await fetch('/api/datasets/by-path', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path }),
    }),
  );
}

export async function listDatasets(): Promise<DatasetListResponse> {
  return json(await fetch('/api/datasets'));
}

export async function getProfile(datasetId: string): Promise<DatasetProfile> {
  return json(await fetch(`/api/datasets/${datasetId}/profile`));
}

export async function createConversation(datasetId: string): Promise<ConversationInfo> {
  return json(
    await fetch('/api/conversations', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ dataset_id: datasetId }),
    }),
  );
}

export async function getTranscript(conversationId: string): Promise<TranscriptResponse> {
  return json(await fetch(`/api/conversations/${conversationId}`));
}

export async function getProvenance(turnId: string): Promise<ProvenanceResponse> {
  return json(await fetch(`/api/turns/${turnId}/provenance`));
}

/** Parse a raw SSE frame ("event: X\ndata: {...}") into a typed event. */
export function parseSseFrame(frame: string): SseEvent | null {
  let event = 'message';
  let data = '';
  for (const line of frame.split('\n')) {
    if (line.startsWith('event:')) event = line.slice(6).trim();
    else if (line.startsWith('data:')) data += line.slice(5).trim();
  }
  if (!data) return null;
  try {
    return { event, data: JSON.parse(data) } as SseEvent;
  } catch {
    return null;
  }
}

/** Stream a turn; invokes onEvent for each parsed SSE event in order. */
export async function streamMessage(
  conversationId: string,
  text: string,
  onEvent: (e: SseEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch(`/api/conversations/${conversationId}/messages`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text }),
    signal,
  });
  if (!res.ok || !res.body) {
    await json(res); // surfaces the structured error
    return;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let sep: number;
    while ((sep = buffer.indexOf('\n\n')) !== -1) {
      const frame = buffer.slice(0, sep);
      buffer = buffer.slice(sep + 2);
      const parsed = parseSseFrame(frame);
      if (parsed) onEvent(parsed);
    }
  }
}
