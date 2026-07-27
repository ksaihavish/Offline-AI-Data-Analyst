/* The pinned analysis panel: KPIs + charts for the selected turn. */

import { formatDelta, formatNumber, deltaDirection } from '../charts/format';
import type { AssistantTurn } from '../hooks/useChat';
import type { DatasetProfile, KPISpec } from '../types';
import { ChartView } from './ChartView';
import { DatasetOverview } from './DatasetOverview';

function KpiCard({ kpi }: { kpi: KPISpec }) {
  const delta = formatDelta(kpi.change);
  const dir = deltaDirection(kpi.change);
  return (
    <div className="kpi">
      <span className="kpi-value">
        {formatNumber(kpi.value as number)}
        {kpi.unit ? <span className="kpi-unit"> {kpi.unit}</span> : null}
      </span>
      <span className="kpi-label">{kpi.label}</span>
      {delta && <span className={`kpi-delta kpi-delta--${dir === 'down' ? 'down' : 'up'}`}>{delta}</span>}
    </div>
  );
}

interface PanelProps {
  turn: AssistantTurn | null;
  profile: DatasetProfile | null;
  onAsk: (q: string) => void;
  onBack: () => void;
}

export function AnalysisPanel({ turn, profile, onAsk, onBack }: PanelProps) {
  if (!turn || !turn.dashboard) {
    return (
      <div className="pane-analysis">
        {profile ? (
          <DatasetOverview profile={profile} onAsk={onAsk} />
        ) : (
          <>
            <h2 className="panel-title">Analysis</h2>
            <p className="panel-empty">
              Ask a question, then click any answer to pin its charts and KPIs here.
            </p>
          </>
        )}
      </div>
    );
  }

  const dash = turn.dashboard;
  return (
    <div className="pane-analysis">
      {profile && (
        <button className="back-link" onClick={onBack}>
          ← Dataset overview
        </button>
      )}
      <h2 className="panel-title">{dash.title || 'Analysis'}</h2>

      {turn.droppedRefs.length > 0 && (
        <div className="info-banner" role="note">
          <span aria-hidden>ℹ</span>
          <span>
            Some of the request couldn&apos;t be answered:{' '}
            {turn.droppedRefs.map((d) => d.detail).join(' ')}
          </span>
        </div>
      )}

      {dash.kpis.length > 0 && (
        <div className="kpi-strip">
          {dash.kpis.map((k, i) => (
            <KpiCard key={`${k.label}-${i}`} kpi={k} />
          ))}
        </div>
      )}

      {dash.charts.map((spec) => (
        <ChartView key={spec.chart_id} spec={spec} />
      ))}
    </div>
  );
}
