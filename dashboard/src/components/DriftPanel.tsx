import type { Drift } from "../api";
import { LIMITS } from "../format";

export function DriftPanel({ drift }: { drift: Drift | null }) {
  if (!drift) return null;
  if (!drift.ready) return <p className="muted pad">Collecting readings ({drift.readings} so far) before comparing with training data.</p>;
  const entries = Object.entries(drift.psi).sort((a, b) => b[1] - a[1]);
  const top = Math.max(0.3, ...entries.map(([, v]) => v));
  return (
    <div className="drift">
      <p className="muted">
        Population stability index of the latest {drift.readings} readings against training data. Above {LIMITS.drift}, the
        fleet no longer looks like what the model learned from.
      </p>
      {entries.map(([sensor, value]) => (
        <div key={sensor} className="drift-row">
          <span className="mono">{sensor}</span>
          <div className="drift-bar">
            <div className={value > LIMITS.drift ? "over" : ""} style={{ width: `${(value / top) * 100}%` }} />
            <span className="drift-limit" style={{ left: `${(LIMITS.drift / top) * 100}%` }} />
          </div>
          <span className="mono">{value.toFixed(2)}</span>
        </div>
      ))}
    </div>
  );
}
