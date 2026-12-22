import type { EngineSummary } from "../api";
import { risk } from "../format";

const LABEL = { critical: "Critical", warning: "Plan maintenance", watch: "Unusual pattern", healthy: "Healthy" } as const;

export function FleetTable({
  engines,
  selected,
  onSelect,
  maxRul = 125,
}: {
  engines: EngineSummary[];
  selected: number | null;
  onSelect: (id: number) => void;
  maxRul?: number;
}) {
  if (engines.length === 0) return <p className="muted pad">No engine has reported yet.</p>;
  return (
    <table className="fleet">
      <thead>
        <tr>
          <th>Engine</th>
          <th>Cycle</th>
          <th>Remaining life</th>
          <th className="wide">80 % range</th>
          <th>Health</th>
          <th>Status</th>
        </tr>
      </thead>
      <tbody>
        {engines.map((e) => {
          const level = risk(e);
          return (
            <tr key={e.engine} className={e.engine === selected ? "selected" : ""} onClick={() => onSelect(e.engine)}>
              <td className="mono">#{e.engine}</td>
              <td className="mono">{e.cycle}</td>
              <td className="mono strong">{Math.round(e.rul)}</td>
              <td className="wide">
                <div className="range" title={`${Math.round(e.low)} to ${Math.round(e.high)} cycles`}>
                  <div className="range-band" style={{ left: `${(e.low / maxRul) * 100}%`, width: `${((e.high - e.low) / maxRul) * 100}%` }} />
                  <div className={`range-point ${level}`} style={{ left: `${(e.rul / maxRul) * 100}%` }} />
                </div>
              </td>
              <td className={`mono ${e.anomaly > 1 ? "warn-text" : ""}`}>{e.anomaly.toFixed(2)}</td>
              <td><span className={`pill ${level}`}>{LABEL[level]}</span></td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}
