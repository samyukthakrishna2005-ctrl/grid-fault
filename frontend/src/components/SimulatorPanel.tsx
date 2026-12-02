import { useState } from 'react';
import { Play, RotateCcw } from 'lucide-react';
import { runSimulation, runMitigation } from '../api/client';

const SCENARIOS = [
  {
    id: 'heatwave',
    label: 'Summer Heatwave',
    tempDelta: 10,
    loadSurge: 18,
    loadTransfer: 0,
  },
  {
    id: 'ev-peak',
    label: 'Evening Load Surge',
    tempDelta: 4,
    loadSurge: 30,
    loadTransfer: 0,
  },
  {
    id: 'transfer-drill',
    label: 'Load Transfer Drill',
    tempDelta: 7,
    loadSurge: 22,
    loadTransfer: 15,
  },
] as const;

export function SimulatorPanel({
  feeder,
  onError,
  onSimulated,
}: {
  feeder: string;
  onError: (m: string | null) => void;
  onSimulated?: () => void;
}) {
  const [tempDelta, setTempDelta] = useState(8);
  const [loadSurge, setLoadSurge] = useState(20);
  const [loadTransfer, setLoadTransfer] = useState(0);
  const [activePreset, setActivePreset] = useState<string | null>(null);
  const [result, setResult] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [showRaw, setShowRaw] = useState(false);

  function applyPreset(preset: (typeof SCENARIOS)[number]) {
    setActivePreset(preset.id);
    setTempDelta(preset.tempDelta);
    setLoadSurge(preset.loadSurge);
    setLoadTransfer(preset.loadTransfer);
    onError(null);
  }

  function resetInputs() {
    setActivePreset(null);
    setTempDelta(8);
    setLoadSurge(20);
    setLoadTransfer(0);
    setResult(null);
    onError(null);
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    onError(null);
    setLoading(true);
    try {
      setResult(
        await runSimulation({
          feeder_id: feeder,
          ambient_temp_delta_c: Number(tempDelta),
          load_surge_pct: Number(loadSurge),
          load_transfer_pct: Number(loadTransfer),
        })
      );
      onSimulated?.();
    } catch (err: any) {
      onError(err.message || 'Simulation failed');
    } finally {
      setLoading(false);
    }
  }

  async function handleMitigate() {
    onError(null);
    setLoading(true);
    try {
      setResult(
        await runMitigation({
          feeder_id: feeder,
          ambient_temp_delta_c: Number(tempDelta),
          load_surge_pct: Number(loadSurge),
        })
      );
      onSimulated?.();
    } catch (err: any) {
      onError(err.message || 'Mitigation failed');
    } finally {
      setLoading(false);
    }
  }

  const plan = result?.plan || result;
  const hasRiskMetrics =
    plan &&
    (plan.baseline_risk_pct !== undefined ||
      plan.projected_risk_pct !== undefined ||
      plan.projected_transformer_temp_c !== undefined ||
      plan.rationale);

  return (
    <form onSubmit={handleSubmit} className="p-6 rounded-xl bg-slate-900 border border-slate-800 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="font-semibold text-base">Digital-Twin Stress Simulator</h2>
          <p className="text-xs text-slate-400">Test field stress conditions and evaluate mitigation plans</p>
        </div>
        <span className="text-xs px-2.5 py-1 rounded-md bg-slate-950 border border-slate-800 text-slate-300">
          Active Feeder: <strong className="text-emerald-400">{feeder}</strong>
        </span>
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <span className="text-[11px] uppercase tracking-wider text-slate-400 mr-1">Scenarios:</span>
        {SCENARIOS.map((preset) => {
          const selected = activePreset === preset.id;
          return (
            <button
              key={preset.id}
              type="button"
              onClick={() => applyPreset(preset)}
              className={`text-xs px-3 py-1 rounded-full border cursor-pointer transition-colors ${
                selected
                  ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/50'
                  : 'bg-slate-950 hover:bg-slate-800 text-slate-300 border-slate-800'
              }`}
            >
              {preset.label}
            </button>
          );
        })}
        <button
          type="button"
          onClick={resetInputs}
          className="ml-auto flex items-center gap-1 text-xs px-2.5 py-1 rounded-md bg-slate-950 hover:bg-slate-800 text-slate-400 hover:text-slate-200 border border-slate-800 cursor-pointer"
        >
          <RotateCcw className="w-3 h-3" />
          <span>Reset</span>
        </button>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <label className="space-y-1 text-xs text-slate-400">
          <span>Ambient Temp Delta (°C)</span>
          <input
            type="number"
            step="0.5"
            value={tempDelta}
            onChange={(e) => {
              setActivePreset(null);
              setTempDelta(Number(e.target.value));
            }}
            className="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-800 text-slate-100 text-sm"
          />
        </label>
        <label className="space-y-1 text-xs text-slate-400">
          <span>Load Surge (%)</span>
          <input
            type="number"
            step="1"
            value={loadSurge}
            onChange={(e) => {
              setActivePreset(null);
              setLoadSurge(Number(e.target.value));
            }}
            className="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-800 text-slate-100 text-sm"
          />
        </label>
        <label className="space-y-1 text-xs text-slate-400">
          <span>Load Transfer (%)</span>
          <input
            type="number"
            step="1"
            value={loadTransfer}
            onChange={(e) => {
              setActivePreset(null);
              setLoadTransfer(Number(e.target.value));
            }}
            className="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-800 text-slate-100 text-sm"
          />
        </label>
      </div>

      <div className="flex flex-wrap items-center gap-2.5">
        <button
          type="submit"
          disabled={loading}
          className="flex items-center gap-2 text-xs font-medium px-4 py-2 rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 cursor-pointer disabled:opacity-50"
        >
          <Play className="w-3.5 h-3.5" />
          <span>{loading ? 'Working...' : 'Run Simulation'}</span>
        </button>

        <button
          type="button"
          disabled={loading}
          onClick={handleMitigate}
          className="text-xs font-medium px-4 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-100 border border-slate-700 cursor-pointer disabled:opacity-50"
        >
          Run Mitigation
        </button>

        {result && (
          <button
            type="button"
            onClick={() => setShowRaw((prev) => !prev)}
            className="ml-auto text-xs px-2.5 py-1.5 rounded-md bg-slate-950 hover:bg-slate-800 text-slate-300 border border-slate-800 cursor-pointer"
          >
            {showRaw ? 'Summary View' : 'Raw JSON'}
          </button>
        )}
      </div>

      {result &&
        (showRaw || !hasRiskMetrics ? (
          <pre className="p-4 rounded-lg bg-slate-950 border border-slate-800 text-xs text-emerald-300 overflow-x-auto max-h-64">
            {JSON.stringify(result, null, 2)}
          </pre>
        ) : (
          <div className="p-4 rounded-lg bg-slate-950 border border-slate-800 space-y-3 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-semibold text-slate-100">
                {plan.title || plan.action_type || 'Latest Run Output'}
              </span>
              {plan.projected_risk_tier && (
                <span className="px-2 py-0.5 rounded-full bg-emerald-950/80 text-emerald-300 border border-emerald-800/60 text-[11px]">
                  Risk Tier: {plan.projected_risk_tier}
                </span>
              )}
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
              {plan.baseline_risk_pct !== undefined && (
                <div className="p-2.5 rounded-md bg-slate-900 border border-slate-800">
                  <div className="text-[11px] text-slate-400">Baseline Risk</div>
                  <div className="font-semibold text-slate-100 mt-0.5">{plan.baseline_risk_pct}%</div>
                </div>
              )}
              {plan.projected_risk_pct !== undefined && (
                <div className="p-2.5 rounded-md bg-slate-900 border border-slate-800">
                  <div className="text-[11px] text-slate-400">Projected Risk</div>
                  <div className="font-semibold text-emerald-300 mt-0.5">{plan.projected_risk_pct}%</div>
                </div>
              )}
              {plan.projected_transformer_temp_c !== undefined && (
                <div className="p-2.5 rounded-md bg-slate-900 border border-slate-800">
                  <div className="text-[11px] text-slate-400">Transformer Temp</div>
                  <div className="font-semibold text-slate-100 mt-0.5">{plan.projected_transformer_temp_c}°C</div>
                </div>
              )}
              {plan.estimated_cost_usd !== undefined && (
                <div className="p-2.5 rounded-md bg-slate-900 border border-slate-800">
                  <div className="text-[11px] text-slate-400">Est. Cost</div>
                  <div className="font-semibold text-slate-100 mt-0.5">${plan.estimated_cost_usd}</div>
                </div>
              )}
            </div>

            {plan.rationale && <p className="text-slate-300 leading-relaxed">{plan.rationale}</p>}
          </div>
        ))}
    </form>
  );
}