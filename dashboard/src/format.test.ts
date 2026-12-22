import { describe, expect, it } from "vitest";
import type { Alert } from "./api";
import { band, countByRisk, linear, path, risk, sortAlerts, ticks } from "./format";

describe("risk", () => {
  it("ranks remaining life before the health score", () => {
    expect(risk({ rul: 10, anomaly: 0 })).toBe("critical");
    expect(risk({ rul: 25, anomaly: 9 })).toBe("warning");
    expect(risk({ rul: 90, anomaly: 1.4 })).toBe("watch");
    expect(risk({ rul: 90, anomaly: 0.4 })).toBe("healthy");
  });

  it("counts a fleet", () => {
    const fleet = [10, 20, 80, 100].map((rul, i) => ({ engine: i, cycle: 1, rul, low: 0, high: 0, anomaly: i === 2 ? 2 : 0 }));
    expect(countByRisk(fleet)).toEqual({ critical: 1, warning: 1, watch: 1, healthy: 1 });
  });
});

describe("chart helpers", () => {
  it("maps a domain onto pixels, including flipped ranges", () => {
    const y = linear([0, 125], [200, 0]);
    expect(y(0)).toBe(200);
    expect(y(125)).toBe(0);
    expect(linear([5, 5], [0, 10])(5)).toBe(0);
  });

  it("draws lines and closed bands", () => {
    expect(path([0, 10], [5, 6])).toBe("M0.0,5.0L10.0,6.0");
    expect(band([0, 10], [1, 2], [3, 4])).toBe("M0.0,3.0L10.0,4.0L10.0,2.0L0.0,1.0Z");
    expect(band([], [], [])).toBe("");
  });

  it("picks round tick values", () => {
    expect(ticks(0, 125)).toEqual([0, 50, 100]);
    expect(ticks(0, 1, 5)).toEqual([0, 0.2, 0.4, 0.6, 0.8, 1]);
    expect(ticks(3, 3)).toEqual([3]);
  });
});

describe("sortAlerts", () => {
  const make = (id: number, severity: Alert["severity"], acknowledged = false): Alert => ({
    id, engine: id, kind: "rul", severity, message: "", cycle: 1, raised: "", acknowledged, cleared: null,
  });

  it("puts unseen critical alerts first, newest first within a level", () => {
    const sorted = sortAlerts([make(1, "warning"), make(2, "critical", true), make(3, "critical"), make(4, "warning")]);
    expect(sorted.map((a) => a.id)).toEqual([3, 4, 1, 2]);
  });
});
