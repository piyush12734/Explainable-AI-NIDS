import type {
  AnalyticsOverview,
  ModelMetrics,
  ClassDistribution,
  GlobalFeatureImportance,
  ConfusionMatrixData,
  SHAPExplanation,
  PredictionResult,
  ReplayStatus,
  HealthStatus,
  EnvironmentInfo,
  UploadResult,
} from '../types';

const BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';

class ApiClient {
  private baseUrl: string;

  constructor(baseUrl: string) {
    this.baseUrl = baseUrl;
  }

  private async request<T>(path: string, options?: RequestInit): Promise<T> {
    const url = `${this.baseUrl}${path}`;
    const response = await fetch(url, {
      headers: {
        'Content-Type': 'application/json',
        ...options?.headers,
      },
      ...options,
    });

    if (!response.ok) {
      let detail = `HTTP ${response.status}`;
      try {
        const err = await response.json();
        detail = err.detail || detail;
      } catch {}
      throw new Error(detail);
    }

    return response.json() as Promise<T>;
  }

  // Health endpoints
  async getHealth(): Promise<HealthStatus> {
    return this.request<HealthStatus>('/api/health');
  }

  async getEnvironment(): Promise<EnvironmentInfo> {
    return this.request<EnvironmentInfo>('/api/environment');
  }

  // Analytics endpoints
  async getOverview(): Promise<AnalyticsOverview> {
    return this.request<AnalyticsOverview>('/api/analytics/overview');
  }

  async getMetrics(): Promise<ModelMetrics> {
    return this.request<ModelMetrics>('/api/analytics/metrics');
  }

  async getClassDistribution(): Promise<ClassDistribution[]> {
    return this.request<ClassDistribution[]>('/api/analytics/class-distribution');
  }

  async getFeatureImportance(): Promise<GlobalFeatureImportance[]> {
    return this.request<GlobalFeatureImportance[]>('/api/analytics/feature-importance');
  }

  async getConfusionMatrix(): Promise<ConfusionMatrixData> {
    return this.request<ConfusionMatrixData>('/api/analytics/confusion-matrix');
  }

  // Prediction endpoints
  async predictSingle(features: Record<string, number>): Promise<PredictionResult> {
    return this.request<PredictionResult>('/api/predict', {
      method: 'POST',
      body: JSON.stringify(features),
    });
  }

  // Explain endpoint
  async explainFlow(features: Record<string, number>, classId?: number): Promise<SHAPExplanation> {
    return this.request<SHAPExplanation>('/api/explain', {
      method: 'POST',
      body: JSON.stringify({ features, class_id: classId }),
    });
  }

  // Upload endpoint
  async uploadCsv(file: File, mapping?: string, onProgress?: (pct: number) => void): Promise<UploadResult> {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      const formData = new FormData();
      formData.append('file', file);
      if (mapping?.trim()) formData.append('mapping', mapping);

      xhr.upload.onprogress = (e) => {
        if (e.lengthComputable && onProgress) {
          onProgress(Math.round((e.loaded / e.total) * 100));
        }
      };

      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          try {
            resolve(JSON.parse(xhr.responseText));
          } catch {
            reject(new Error('Invalid JSON response'));
          }
        } else {
          try {
            const err = JSON.parse(xhr.responseText);
            reject(new Error(err.detail || `HTTP ${xhr.status}`));
          } catch {
            reject(new Error(`HTTP ${xhr.status}`));
          }
        }
      };

      xhr.onerror = () => reject(new Error('Network error'));
      xhr.open('POST', `${this.baseUrl}/api/upload/csv`);
      xhr.send(formData);
    });
  }

  // Replay endpoints
  async getReplayStatus(): Promise<ReplayStatus> {
    return this.request<ReplayStatus>('/api/replay/status');
  }

  async startReplay(speed: number = 2, source: "demo" | "uploaded" = "demo"): Promise<void> {
    return this.request<void>('/api/replay/start', {
      method: 'POST',
      body: JSON.stringify({ speed, source }),
    });
  }

  async uploadReplayCsv(file: File, mapping?: string): Promise<{ filename: string; row_count: number; feature_count: number; source: string; dataset_type?: string; adapter?: Record<string, unknown> }> {
    return new Promise((resolve, reject) => {
      const formData = new FormData();
      formData.append("file", file);
      if (mapping?.trim()) formData.append("mapping", mapping);
      const xhr = new XMLHttpRequest();
      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          try { resolve(JSON.parse(xhr.responseText)); }
          catch { reject(new Error("Invalid JSON response")); }
        } else {
          try { reject(new Error(JSON.parse(xhr.responseText).detail || `HTTP ${xhr.status}`)); }
          catch { reject(new Error(`HTTP ${xhr.status}`)); }
        }
      };
      xhr.onerror = () => reject(new Error("Network error"));
      xhr.open("POST", `${this.baseUrl}/api/replay/upload`);
      xhr.send(formData);
    });
  }

  async pauseReplay(): Promise<void> {
    return this.request<void>('/api/replay/pause', { method: 'POST', body: '{}' });
  }

  async resumeReplay(): Promise<void> {
    return this.request<void>('/api/replay/resume', { method: 'POST', body: '{}' });
  }

  async stopReplay(): Promise<void> {
    return this.request<void>('/api/replay/stop', { method: 'POST', body: '{}' });
  }

  // Demo flows for explorer/explainability
  async getDemoFlows(page: number = 1, pageSize: number = 20, search?: string, filterClass?: string, filterType?: string, minConf?: number, maxConf?: number): Promise<{ flows: Array<Record<string, unknown>>; total: number; page: number; page_size: number }> {
    const params = new URLSearchParams({
      page: String(page),
      page_size: String(pageSize),
    });
    if (search) params.set('search', search);
    if (filterClass) params.set('class_name', filterClass);
    if (filterType) params.set('flow_type', filterType);
    if (minConf !== undefined) params.set('min_confidence', String(minConf));
    if (maxConf !== undefined) params.set('max_confidence', String(maxConf));
    return this.request<{ flows: Array<Record<string, unknown>>; total: number; page: number; page_size: number }>(`/api/analytics/flows?${params}`);
  }
}

export const apiClient = new ApiClient(BASE_URL);
export default apiClient;
