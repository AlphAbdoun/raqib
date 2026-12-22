import { useCallback, useEffect, useState } from "react";
import { type Alert, type Drift, type EngineDetail as Detail, type EngineSummary, type ServiceInfo, api } from "./api";
import { AlertsPanel } from "./components/AlertsPanel";
import { DriftPanel } from "./components/DriftPanel";
import { EngineDetail } from "./components/EngineDetail";
import { FleetTable } from "./components/FleetTable";
import { countByRisk } from "./format";

const REFRESH_MS = 2000;

export function App() {
  const [info, setInfo] = useState<ServiceInfo | null>(null);
  const [engines, setEngines] = useState<EngineSummary[]>([]);
  const [alerts, setAlerts] = useState<Alert[]>([]);
  const [drift, setDrift] = useState<Drift | null>(null);
  const [selected, setSelected] = useState<number | null>(null);
  const [detail, setDetail] = useState<Detail | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const [i, e, a, d] = await Promise.all([api.info(), api.engines(), api.alerts(), api.drift()]);
      setInfo(i);
      setEngines(e);
      setAlerts(a);
      setDrift(d);
      setError(null);
      const target = selected ?? e[0]?.engine ?? null;
      if (target !== selected) setSelected(target);
      setDetail(target === null ? null : await api.engine(target).catch(() => null));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }, [selected]);

  useEffect(() => {
    void refresh();
    const timer = window.setInterval(() => void refresh(), REFRESH_MS);
    return () => window.clearInterval(timer);
  }, [refresh]);

  const counts = countByRisk(engines);
  const acknowledge = async (id: number) => {
    await api.acknowledge(id);
    void refresh();
  };
  const reset = async (id: number) => {
    await api.reset(id);
    setSelected(null);
    void refresh();
  };

  return (
    <div className="app">
      <header>
        <div className="brand">
          <span className="logo" aria-hidden="true" />
          <div>
            <h1>Raqib</h1>
            <p className="muted">Fleet health and remaining useful life</p>
          </div>
        </div>
        <div className="service">
          {error ? (
            <span className="pill critical">Service unreachable</span>
          ) : info ? (
            <>
              <span className="pill healthy">Live</span>
              <span className="muted">
                {info.model.toUpperCase()} on {info.dataset} · window {info.window} · {Math.round(info.interval * 100)} % range
              </span>
            </>
          ) : (
            <span className="muted">Connecting…</span>
          )}
        </div>
      </header>

      <section className="kpis">
        <Kpi label="Engines reporting" value={engines.length} />
        <Kpi label="Critical, under 15 cycles" value={counts.critical} tone="critical" />
        <Kpi label="Plan maintenance, under 30" value={counts.warning} tone="warning" />
        <Kpi label="Unusual sensor pattern" value={counts.watch} tone="watch" />
        <Kpi label="Sensors drifting" value={drift?.ready ? drift.drifting.length : "–"} tone={drift?.drifting.length ? "warning" : undefined} />
      </section>

      <main>
        <section className="panel fleet-panel">
          <h2>Fleet, closest to failure first</h2>
          <FleetTable engines={engines} selected={selected} onSelect={setSelected} />
        </section>
        <section className="panel">
          <EngineDetail engine={detail} onReset={reset} />
        </section>
        <section className="panel">
          <h2>Active alerts</h2>
          <AlertsPanel alerts={alerts} onAck={acknowledge} onSelect={setSelected} />
        </section>
        <section className="panel">
          <h2>Data drift</h2>
          <DriftPanel drift={drift} />
        </section>
      </main>
    </div>
  );
}

function Kpi({ label, value, tone }: { label: string; value: number | string; tone?: string }) {
  return (
    <div className={`kpi ${tone ?? ""}`}>
      <span className="kpi-value">{value}</span>
      <span className="kpi-label">{label}</span>
    </div>
  );
}
