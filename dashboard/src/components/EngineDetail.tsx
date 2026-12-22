import type { EngineDetail as Detail } from "../api";
import { Sparkline } from "./Sparkline";
import { TrendChart } from "./TrendChart";

export function EngineDetail({ engine, onReset, maxRul }: { engine: Detail | null; onReset: (id: number) => void; maxRul?: number }) {
  if (!engine) return <p className="muted pad">Select an engine to see its trend.</p>;
  return (
    <div className="detail">
      <div className="detail-head">
        <div>
          <h2>Engine #{engine.engine}</h2>
          <p className="muted">
            Cycle {engine.cycle} · about <strong>{Math.round(engine.rul)}</strong> {Math.round(engine.rul) === 1 ? "cycle" : "cycles"} left,
            likely between {Math.round(engine.low)} and {Math.round(engine.high)} · health score {engine.anomaly.toFixed(2)}
          </p>
        </div>
        <button onClick={() => onReset(engine.engine)} title="The engine starts a new life after maintenance">
          Maintenance done
        </button>
      </div>
      <TrendChart trend={engine.trend} maxRul={maxRul} />
      <h3>Sensors, last {engine.cycles.length} cycles</h3>
      <div className="sparks">
        {Object.entries(engine.sensors).map(([name, values]) => (
          <Sparkline key={name} label={name} values={values} />
        ))}
      </div>
    </div>
  );
}
