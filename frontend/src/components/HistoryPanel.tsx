import { useEffect, useState } from 'react';
import { executeMitigation, getSimulationHistory, getMitigationHistory } from '../api/client';

function formatTime(value?: string) {
  if (!value) return '';
  const d = new Date(value);
  return Number.isNaN(d.getTime()) ? value : d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

export function HistoryPanel({ refreshKey }: { refreshKey: number }) {
  const [sims, setSims] = useState<any[]>([]);
  const [mits, setMits] = useState<any[]>([]);
  const [showRaw, setShowRaw] = useState(false);
  const [executingUuid, setExecutingUuid] = useState<string | null>(null);
  const [executeError, setExecuteError] = useState<string | null>(null);

  async function refreshMitigations() {
    const d = await getMitigationHistory();
    setMits(Array.isArray(d) ? d : (d.logs || d.items || []));
  }

  async function handleExecute(actionUuid: string) {
    try {
      setExecuteError(null);
      setExecutingUuid(actionUuid);
      await executeMitigation(actionUuid);
      await refreshMitigations();
    } catch (err: any) {
      setExecuteError(err?.message || 'Failed to execute mitigation.');
    } finally {
      setExecutingUuid(null);
    }
  }

  useEffect(() => {
    getSimulationHistory()
      .then((d) => setSims(Array.isArray(d) ? d : (d.runs || d.items || [])))
      .catch(() => {});
    refreshMitigations().catch(() => {});
  }, [refreshKey]);

  const recentSims = sims.slice(0, 3);
  const recentMits = mits.slice(0, 3);

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between">
        <span className="text-xs text-slate-400">Showing latest 3 entries per log</span>
        <button
          type="button"
          onClick={() => setShowRaw((prev) => !prev)}
          className="text-xs px-2.5 py-1 rounded-md bg-slate-900 hover:bg-slate-800 text-slate-300 border border-slate-800 cursor-pointer"
        >
          {showRaw ? 'Card View' : 'Raw JSON'}
        </button>
      </div>

      {executeError && (
        <div className="text-xs text-rose-300 bg-rose-950/60 border border-rose-800/60 rounded-lg px-3 py-2">
          {executeError}
        </div>
      )}

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className="p-5 rounded-xl bg-slate-900 border border-slate-800 space-y-3">
          <h3 className="font-semibold text-sm">Recent Simulations ({sims.length})</h3>
          {showRaw ? (
            <pre className="text-xs text-slate-300 bg-slate-950 p-3 rounded-lg border border-slate-800 max-h-60 overflow-auto">
              {JSON.stringify(recentSims, null, 2)}
            </pre>
          ) : recentSims.length === 0 ? (
            <p className="text-xs text-slate-400">No simulations recorded yet.</p>
          ) : (
            <div className="space-y-2.5 max-h-60 overflow-auto pr-1">
              {recentSims.map((sim, idx) => (
                <div
                  key={sim.id ?? sim.run_uuid ?? idx}
                  className="p-3 rounded-lg bg-slate-950/90 border border-slate-800 space-y-1.5 text-xs"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-slate-100">
                      {sim.feeder_id || 'Feeder'}
                      {sim.target_feeder_id ? ` → ${sim.target_feeder_id}` : ''}
                    </span>
                    <span className="text-[11px] text-slate-400">
                      {formatTime(sim.created_at_utc || sim.created_at)}
                    </span>
                  </div>
                  <div className="flex flex-wrap gap-2 text-[11px] text-slate-300">
                    {sim.ambient_temp_delta_c !== undefined && (
                      <span className="px-2 py-0.5 rounded bg-slate-900 border border-slate-800">
                        Temp +{sim.ambient_temp_delta_c}°C
                      </span>
                    )}
                    {sim.load_surge_pct !== undefined && (
                      <span className="px-2 py-0.5 rounded bg-slate-900 border border-slate-800">
                        Surge +{sim.load_surge_pct}%
                      </span>
                    )}
                    {sim.load_transfer_pct !== undefined && sim.load_transfer_pct > 0 && (
                      <span className="px-2 py-0.5 rounded bg-slate-900 border border-slate-800">
                        Transfer {sim.load_transfer_pct}%
                      </span>
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="p-5 rounded-xl bg-slate-900 border border-slate-800 space-y-3">
          <h3 className="font-semibold text-sm">Recent Mitigations ({mits.length})</h3>
          {showRaw ? (
            <pre className="text-xs text-slate-300 bg-slate-950 p-3 rounded-lg border border-slate-800 max-h-60 overflow-auto">
              {JSON.stringify(recentMits, null, 2)}
            </pre>
          ) : recentMits.length === 0 ? (
            <p className="text-xs text-slate-400">No mitigations recorded yet.</p>
          ) : (
            <div className="space-y-2.5 max-h-60 overflow-auto pr-1">
              {recentMits.map((mit, idx) => (
                <div
                  key={mit.id ?? mit.action_uuid ?? idx}
                  className="p-3 rounded-lg bg-slate-950/90 border border-slate-800 space-y-1.5 text-xs"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-slate-100">
                      {mit.title || mit.action_type || 'Mitigation Action'}
                    </span>
                    <div className="flex items-center gap-2 shrink-0">
                      {mit.status !== 'executed' && mit.action_uuid && (
                        <button
                          type="button"
                          disabled={executingUuid === mit.action_uuid}
                          onClick={() => handleExecute(mit.action_uuid)}
                          className="px-2 py-0.5 text-xs rounded bg-emerald-600 hover:bg-emerald-500 text-white disabled:opacity-50 cursor-pointer"
                        >
                          {executingUuid === mit.action_uuid ? 'Executing...' : 'Execute'}
                        </button>
                      )}
                      {mit.status && (
                        <span className="text-[11px] px-2 py-0.5 rounded-full bg-emerald-950/80 text-emerald-300 border border-emerald-800/60 capitalize">
                          {mit.status}
                        </span>
                      )}
                    </div>
                  </div>
                  <div className="flex items-center justify-between text-[11px] text-slate-400">
                    <span>Feeder: {mit.feeder_id || '—'}</span>
                    {mit.baseline_risk_pct !== undefined && (
                      <span>
                        Baseline risk: <strong className="text-slate-200">{mit.baseline_risk_pct}%</strong>
                        {mit.projected_risk_pct !== undefined ? ` → ${mit.projected_risk_pct}%` : ''}
                      </span>
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}