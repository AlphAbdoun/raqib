import { linear, path } from "../format";

export function Sparkline({ label, values }: { label: string; values: number[] }) {
  const w = 150;
  const h = 40;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const x = linear([0, Math.max(values.length - 1, 1)], [2, w - 2]);
  const y = linear([min, max], [h - 3, 3]);
  const last = values[values.length - 1];
  return (
    <div className="spark">
      <div className="spark-head">
        <span>{label}</span>
        <span className="muted">{last === undefined ? "" : last.toFixed(2)}</span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} aria-hidden="true">
        <path d={path(values.map((_, i) => x(i)), values.map(y))} />
      </svg>
    </div>
  );
}
