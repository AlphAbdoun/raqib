export interface ServiceInfo {
  status: string;
  version: string;
  model: string;
  dataset: string;
  window: number;
  interval: number;
  engines: number;
}

export interface EngineSummary {
  engine: number;
  cycle: number;
  rul: number;
  low: number;
  high: number;
  anomaly: number;
}

export interface TrendPoint {
  cycle: number;
  rul: number;
  low: number;
  high: number;
  anomaly: number;
}

export interface Alert {
  id: number;
  engine: number;
  kind: "rul" | "anomaly";
  severity: "warning" | "critical";
  message: string;
  cycle: number;
  raised: string;
  acknowledged: boolean;
  cleared: string | null;
}

export interface EngineDetail extends EngineSummary {
  trend: TrendPoint[];
  cycles: number[];
  sensors: Record<string, number[]>;
  alerts: Alert[];
}

export interface Drift {
  readings: number;
  ready: boolean;
  psi: Record<string, number>;
  drifting: string[];
}

const BASE = import.meta.env.VITE_API ?? "/api";

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${BASE}${path}`, init);
  if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
  return response.status === 204 ? (undefined as T) : ((await response.json()) as T);
}

export const api = {
  info: () => call<ServiceInfo>("/health"),
  engines: () => call<EngineSummary[]>("/engines"),
  engine: (id: number) => call<EngineDetail>(`/engines/${id}?recent=120`),
  alerts: () => call<Alert[]>("/alerts"),
  drift: () => call<Drift>("/drift"),
  acknowledge: (id: number) => call<Alert>(`/alerts/${id}/ack`, { method: "POST" }),
  reset: (id: number) => call<void>(`/engines/${id}`, { method: "DELETE" }),
};
