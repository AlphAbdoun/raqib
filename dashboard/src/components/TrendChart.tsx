import type { TrendPoint } from "../api";
import { LIMITS, band, linear, path, ticks } from "../format";

const W = 640;
const H = 220;
const PAD = { left: 40, right: 12, top: 12, bottom: 26 };

export function TrendChart({ trend, maxRul = 125 }: { trend: TrendPoint[]; maxRul?: number }) {
  if (trend.length < 2) return <p className="muted">Waiting for more cycles.</p>;
  const cycles = trend.map((t) => t.cycle);
  const x = linear([cycles[0] ?? 0, cycles[cycles.length - 1] ?? 1], [PAD.left, W - PAD.right]);
  const y = linear([0, maxRul], [H - PAD.bottom, PAD.top]);
  const xs = cycles.map(x);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="chart" role="img" aria-label="Remaining useful life over cycles">
      {ticks(0, maxRul).map((v) => (
        <g key={v}>
          <line x1={PAD.left} x2={W - PAD.right} y1={y(v)} y2={y(v)} className="grid" />
          <text x={PAD.left - 6} y={y(v) + 4} className="axis" textAnchor="end">{v}</text>
        </g>
      ))}
      {ticks(cycles[0] ?? 0, cycles[cycles.length - 1] ?? 1, 6).map((v) => (
        <text key={v} x={x(v)} y={H - 8} className="axis" textAnchor="middle">{v}</text>
      ))}
      <rect x={PAD.left} y={y(LIMITS.warning)} width={W - PAD.left - PAD.right} height={y(0) - y(LIMITS.warning)} className="zone-warning" />
      <rect x={PAD.left} y={y(LIMITS.critical)} width={W - PAD.left - PAD.right} height={y(0) - y(LIMITS.critical)} className="zone-critical" />
      <path d={band(xs, trend.map((t) => y(t.low)), trend.map((t) => y(t.high)))} className="interval" />
      <path d={path(xs, trend.map((t) => y(t.rul)))} className="line" />
    </svg>
  );
}
