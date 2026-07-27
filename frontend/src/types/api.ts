/*
 * API types — mirror of backend/api/schemas.py, generated from the OpenAPI
 * schema in ./openapi.json (regenerate with `npm run gen:types`, which runs
 * openapi-typescript against the exported schema). Do not hand-edit shapes.
 */

export type ChartType = 'line' | 'bar' | 'donut' | 'scatter' | 'anomaly';

export interface AxisSpec {
  label: string;
  column: string;
  dtype: string;
}

export interface SeriesSpec {
  name: string;
  column: string;
  values: (number | string | null)[];
  color: string | null;
}

export interface AnnotationSpec {
  label: string;
  annotation_type: string;
  value: number | string | null;
  axis: string;
}

export interface ChartOverride {
  requested: string;
  selected: string;
  rule: string;
  shape_evidence: Record<string, unknown>;
}

export interface ChartSpec {
  chart_type: ChartType;
  title: string;
  x_axis: AxisSpec;
  y_axis: AxisSpec;
  series: SeriesSpec[];
  data_rows: Record<string, unknown>[];
  annotations: AnnotationSpec[];
  source_columns: string[];
  chart_id: string;
  override: ChartOverride | null;
  metadata: Record<string, unknown>;
}

export interface KPISpec {
  label: string;
  value: number | string;
  unit: string;
  change: number | null;
  change_label: string;
}

export interface DashboardSpec {
  charts: ChartSpec[];
  kpis: KPISpec[];
  summary: string;
  title: string;
}

export interface ColumnProfile {
  name: string;
  dtype: string;
  null_ratio: number;
  unique_count: number;
  min_value: number | null;
  max_value: number | null;
  mean: number | null;
  outlier_count: number;
  top_values: string[];
  sample_values: string[];
}

export interface DatasetProfile {
  dataset_id: string;
  row_count: number;
  column_count: number;
  file_name: string;
  columns: Record<string, ColumnProfile>;
  all_null_columns: string[];
}

export interface HealthResponse {
  status: string;
  ollama: boolean;
  model: string;
  model_available: boolean;
}

export interface DatasetInfo {
  id: string;
  name: string;
  sheet: string | null;
  row_count: number;
  column_count: number;
}

export interface DatasetListResponse {
  datasets: DatasetInfo[];
}

export interface ConversationInfo {
  conversation_id: string;
  dataset_id: string;
  dataset_name: string;
}

export interface DroppedRef {
  step_index: number;
  reason: string;
  detail: string;
  original_step_description: string;
}

export interface TurnView {
  turn_id: string | null;
  role: 'user' | 'assistant' | 'system';
  message: string;
  intent_class: string;
  plan_summary: string;
  resolved_reference: string | null;
  dropped_refs: DroppedRef[];
  dashboard: DashboardSpec | null;
  has_provenance: boolean;
  suggestions: string[];
  trace: TurnTrace | null;
}

export interface ActiveFilter {
  label: string;
  lift_message: string;
}

export interface TranscriptResponse {
  conversation_id: string;
  dataset_id: string;
  turns: TurnView[];
  active_filters: ActiveFilter[];
}

export interface StageTiming {
  stage: string;
  ms: number;
}

export interface TurnTrace {
  stages: StageTiming[];
  llm_calls: number;
  cache_hit: boolean;
}

export interface NumberProvenance {
  operation: string | null;
  source_columns: string[];
  aggregations_applied: string[];
  columns: string[];
  row_count: number;
  plan_steps: Record<string, unknown>[];
  dropped_refs: DroppedRef[];
}

export interface ProvenanceResponse {
  turn_id: string;
  provenance: NumberProvenance;
}

/* SSE event payloads streamed by POST /conversations/{id}/messages */
export type SseEvent =
  | { event: 'stage'; data: { stage: string } }
  | { event: 'reply'; data: { text: string } }
  | {
      event: 'charts';
      data: {
        turn_id: string;
        intent_class: string;
        resolved_reference: string | null;
        dropped_refs: DroppedRef[];
        dashboard: DashboardSpec | null;
        active_filters: ActiveFilter[];
        suggestions: string[];
      };
    }
  | { event: 'trace'; data: TurnTrace }
  | { event: 'done'; data: { turn_id: string } }
  | { event: 'error'; data: { code: string; message: string } };
