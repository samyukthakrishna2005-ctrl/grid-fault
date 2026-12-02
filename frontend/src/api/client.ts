import type { SimulationRequest } from '../types/gridfault';

const API_BASE = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000';

export async function checkBackendHealth(): Promise<boolean> {
  try {
    const res = await fetch(`${API_BASE}/health`);
    return res.ok;
  } catch {
    return false;
  }
}

export async function getTelemetry(feederId?: string) {
  const url = feederId ? `${API_BASE}/api/v1/telemetry?feeder_id=${encodeURIComponent(feederId)}` : `${API_BASE}/api/v1/telemetry`;
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Telemetry failed: ${res.status}`);
  return res.json();
}

export async function getSimulationHistory() {
  const res = await fetch(`${API_BASE}/api/v1/simulations`);
  if (!res.ok) throw new Error(`Simulations failed: ${res.status}`);
  return res.json();
}

export async function getMitigationHistory() {
  const res = await fetch(`${API_BASE}/api/v1/mitigations`);
  if (!res.ok) throw new Error(`Mitigations failed: ${res.status}`);
  return res.json();
}

export async function runSimulation(payload: SimulationRequest) {
  const res = await fetch(`${API_BASE}/api/v1/simulate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(`Simulation failed: ${res.status}`);
  return res.json();
}

export async function runMitigation(payload: { feeder_id: string; ambient_temp_delta_c: number; load_surge_pct: number }) {
  const r = await fetch(`${API_BASE}/api/v1/mitigate`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}
export async function executeMitigation(actionUuid: string, operatorId = 'operator-ui') {
  const res = await fetch(`${API_BASE}/api/v1/mitigations/${encodeURIComponent(actionUuid)}/execute`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ operator_id: operatorId }),
  });
  if (!res.ok) {
    throw new Error(`Failed to execute mitigation (${res.status})`);
  }
  return res.json();
}