/* App shell: chat-first (transcript ~60% left), analysis panel pinned right. */

import { useCallback, useState } from 'react';

import { AnalysisPanel } from './components/AnalysisPanel';
import { AnalyzingState, EmptyState, SheetPicker } from './components/EmptyState';
import { MessageBox } from './components/MessageBox';
import { Transcript } from './components/Transcript';
import { useChat } from './hooks/useChat';
import { useHealth } from './hooks/useHealth';
import {
  ApiError,
  createConversation,
  getProfile,
  registerSample,
  registerUpload,
} from './services/api';
import type { ConversationInfo, DatasetInfo, DatasetProfile } from './types';

function App() {
  const { modelOffline, reachable } = useHealth();
  const [dataset, setDataset] = useState<DatasetInfo | null>(null);
  const [conversation, setConversation] = useState<ConversationInfo | null>(null);
  const [profile, setProfile] = useState<DatasetProfile | null>(null);
  const [pendingSheets, setPendingSheets] = useState<DatasetInfo[] | null>(null);
  const [onboardError, setOnboardError] = useState<string | null>(null);
  const [analyzeStep, setAnalyzeStep] = useState<number | null>(null); // null = not analyzing

  const chat = useChat(conversation);

  const openDataset = useCallback(async (info: DatasetInfo) => {
    setOnboardError(null);
    setAnalyzeStep(2); // uploaded + profiled server-side; now finishing
    try {
      const [conv, prof] = await Promise.all([createConversation(info.id), getProfile(info.id)]);
      setDataset(info);
      setProfile(prof);
      setConversation(conv);
      setPendingSheets(null);
      setAnalyzeStep(3);
    } catch (err) {
      setAnalyzeStep(null);
      setOnboardError(err instanceof ApiError ? err.message : 'Could not start a conversation.');
    }
  }, []);

  const handleDatasets = useCallback(
    (datasets: DatasetInfo[]) => {
      if (datasets.length === 1) return openDataset(datasets[0]);
      setAnalyzeStep(null);
      setPendingSheets(datasets);
    },
    [openDataset],
  );

  const register = useCallback(
    async (fn: () => Promise<{ datasets: DatasetInfo[] }>, failMsg: string) => {
      setOnboardError(null);
      setAnalyzeStep(0); // uploading
      try {
        setAnalyzeStep(1); // profiling (server does load + profile in this call)
        const res = await fn();
        await handleDatasets(res.datasets);
      } catch (err) {
        setAnalyzeStep(null);
        setOnboardError(err instanceof ApiError ? err.message : failMsg);
      }
    },
    [handleDatasets],
  );

  const onFile = useCallback(
    (file: File) => register(() => registerUpload(file), 'Could not register that file.'),
    [register],
  );
  const onSample = useCallback(
    () => register(() => registerSample(), 'Could not load the sample.'),
    [register],
  );

  if (pendingSheets) {
    return <SheetPicker sheets={pendingSheets} onOpen={openDataset} />;
  }
  if (!conversation || !dataset) {
    return analyzeStep !== null ? (
      <AnalyzingState step={analyzeStep} />
    ) : (
      <EmptyState onFile={onFile} onSample={onSample} error={onboardError} busy={false} />
    );
  }

  return (
    <div className="shell">
      <header className="topbar">
        <span className="brand">Offline Data Analyst</span>
        <span className={`health-dot health-dot--${reachable && !modelOffline ? 'ok' : 'warn'}`} />
        <span className="health-text">
          {!reachable ? 'backend offline' : modelOffline ? 'model offline' : 'ready'}
        </span>
      </header>

      {reachable && modelOffline && (
        <div className="banner-offline">
          Model offline — chat stays usable for meta and provenance questions.
        </div>
      )}
      {chat.error && <div className="banner-error">{chat.error}</div>}

      <div className="app">
        <div className="pane-chat">
          <Transcript
            turns={chat.turns}
            pending={chat.pending}
            pinnedTurnId={chat.pinnedTurnId}
            onPin={chat.pinTurn}
            onQuickReply={chat.send}
          />
          <MessageBox
            datasetName={dataset.sheet ? `${dataset.name} · ${dataset.sheet}` : dataset.name}
            activeFilters={chat.activeFilters}
            busy={chat.busy}
            modelOffline={modelOffline}
            onSend={chat.send}
            onDismissFilter={chat.send}
          />
        </div>
        <AnalysisPanel
          turn={chat.pinnedTurn}
          profile={profile}
          onAsk={chat.send}
          onBack={() => chat.pinTurn(null)}
        />
      </div>
    </div>
  );
}

export default App;
