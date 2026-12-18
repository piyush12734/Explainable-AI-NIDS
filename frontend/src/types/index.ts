// Core prediction types
export interface PredictionResult {
  class_id: number;
  class_name: string;
  confidence: number;
  probabilities: Record<string, number>;
}

export interface FlowRecord {
  flow_id: number;
  timestamp: string;
  features: Record<string, number>;
  prediction: PredictionResult;
  label?: string;
}

// SHAP types
export interface SHAPContributor {
  feature: string;
  value: number;
  feature_value: number;
  description?: string;
}

export interface SHAPExplanation {
  flow_id?: number;
  class_name: string;
  class_id: number;
  positive_contributors: SHAPContributor[];
  negative_contributors: SHAPContributor[];
  all_contributions: SHAPContributor[];
}

export interface GlobalFeatureImportance {
  feature: string;
  importance: number;
  rank: number;
}

// Analytics types
export interface ClassDistribution {
  class_name: string;
  count: number;
  percentage: number;
}

export interface ModelMetrics {
  model: string;
  dataset: string;
  baseline: MetricsSet;
  external_augmented: MetricsSet;
  notes: string[];
}

export interface MetricsSet {
  accuracy: number;
  balanced_accuracy: number;
  macro_f1: number;
  weighted_f1: number;
  macro_pr_auc: number;
  log_loss: number;
}

export interface AnalyticsOverview {
  total: number;
  benign: number;
  attacks: number;
  attack_rate: number;
  class_distribution: ClassDistribution[];
  recent_alerts: FlowRecord[];
}

export interface ConfusionMatrixData {
  labels: string[];
  matrix: number[][];
  per_class_metrics: PerClassMetrics[];
}

export interface PerClassMetrics {
  class_name: string;
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

// Replay types
export interface ReplayEvent {
  type: 'flow' | 'stats' | 'status' | 'error';
  flow_id?: number;
  features?: Record<string, number>;
  prediction?: PredictionResult;
  timestamp?: string;
  stats?: ReplayStats;
  status?: string;
  message?: string;
}

export interface ReplayStats {
  processed: number;
  benign: number;
  attacks: number;
  attack_rate: number;
  last_attack_class?: string;
}

export interface ReplayStatus {
  state: 'idle' | 'running' | 'paused' | 'stopped';
  speed: number;
  processed: number;
  benign: number;
  attacks: number;
  total_flows: number;
}

// Health types
export interface HealthStatus {
  status: string;
  model_loaded: boolean;
  feature_count: number;
  class_count: number;
  shap_available: boolean;
  feature_names?: string[];
  class_names?: string[];
}

export interface EnvironmentInfo {
  python_version: string;
  packages: Record<string, string>;
  platform: string;
}

// Upload types
export interface UploadResult {
  total_rows: number;
  predictions: UploadPrediction[];
  class_distribution: ClassDistribution[];
  processing_time_ms: number;
}

export interface UploadPrediction {
  row_index: number;
  class_name: string;
  confidence: number;
  class_id: number;
}

// API error
export interface ApiError {
  detail: string;
  status: number;
}
