import type { Alert } from "../api";
import { sortAlerts } from "../format";

export function AlertsPanel({ alerts, onAck, onSelect }: { alerts: Alert[]; onAck: (id: number) => void; onSelect: (id: number) => void }) {
  if (alerts.length === 0) return <p className="muted pad">No active alerts.</p>;
  return (
    <ul className="alerts">
      {sortAlerts(alerts).map((a) => (
        <li key={a.id} className={`${a.severity} ${a.acknowledged ? "seen" : ""}`}>
          <button className="link" onClick={() => onSelect(a.engine)}>Engine #{a.engine}</button>
          <span className="alert-text">{a.message}</span>
          <span className="muted mono">cycle {a.cycle}</span>
          {a.acknowledged ? <span className="muted">Seen</span> : <button onClick={() => onAck(a.id)}>Acknowledge</button>}
        </li>
      ))}
    </ul>
  );
}
