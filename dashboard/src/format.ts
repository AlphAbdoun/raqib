import type { Alert, EngineSummary } from "./api";

export type Risk = "critical" | "warning" | "watch" | "healthy";

export const LIMITS = { critical: 15, warning: 30, anomaly: 1, drift: 0.2 } as const;

/** Worst of the two signals: remaining life and the health score. */
export function risk(engine: Pick<EngineSummary, "rul" | "anomaly">): Risk {
  if (engine.rul <= LIMITS.critical) return "critical";
  if (engine.rul <= LIMITS.warning) return "warning";
  if (engine.anomaly > LIMITS.anomaly) return "watch";
  return "healthy";
}

export function countByRisk(engines: EngineSummary[]): Record<Risk, number> {
  const counts: Record<Risk, number> = { critical: 0, warning: 0, watch: 0, healthy: 0 };
  for (const engine of engines) counts[risk(engine)] += 1;
  return counts;
}

export function cycles(value: number): string {
  return `${Math.round(value)} cycles`;
}

export interface Scale {
  (value: number): number;
}

export function linear(domain: [number, number], range: [number, number]): Scale {
  const [d0, d1] = domain;
  const [r0, r1] = range;
  const span = d1 - d0 || 1;
  return (value) => r0 + ((value - d0) / span) * (r1 - r0);
}

/** SVG path through points, skipping none; empty input gives an empty path. */
export function path(xs: number[], ys: number[]): string {
  return xs.map((x, i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)},${(ys[i] ?? 0).toFixed(1)}`).join("");
}

/** Closed band between a lower and an upper series, for interval shading. */
export function band(xs: number[], low: number[], high: number[]): string {
  if (xs.length === 0) return "";
  const top = xs.map((x, i) => `${x.toFixed(1)},${(high[i] ?? 0).toFixed(1)}`);
  const bottom = xs.map((x, i) => `${x.toFixed(1)},${(low[i] ?? 0).toFixed(1)}`).reverse();
  return `M${top.join("L")}L${bottom.join("L")}Z`;
}

export function sortAlerts(alerts: Alert[]): Alert[] {
  const rank = { critical: 0, warning: 1 } as const;
  return [...alerts].sort(
    (a, b) => Number(a.acknowledged) - Number(b.acknowledged) || rank[a.severity] - rank[b.severity] || b.id - a.id,
  );
}

export function ticks(min: number, max: number, count = 4): number[] {
  if (max <= min) return [min];
  const raw = (max - min) / count;
  const magnitude = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * magnitude).find((s) => s >= raw) ?? raw;
  const out: number[] = [];
  for (let v = Math.ceil(min / step) * step; v <= max + 1e-9; v += step) out.push(Number(v.toFixed(6)));
  return out;
}
