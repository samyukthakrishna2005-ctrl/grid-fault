import { SimulatorPanel } from './components/SimulatorPanel';
import { HistoryPanel } from './components/HistoryPanel';
// from './components/SimulatorPanel';
import { useEffect, useState } from 'react';
import { Activity, Server, RefreshCw } from 'lucide-react';
import { ResponsiveContainer, LineChart, Line, XAxis, YAxis, Tooltip, CartesianGrid } from 'recharts';
import { checkBackendHealth, getTelemetry } from './api/client';

const FEEDERS = ['FDR-01', 'FDR-02', 'FDR-03'];

export default function App() {
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);
  const [feeder, setFeeder] = useState<string>('FDR-01');
  const [rows, setRows] = useState<any[]>([]);
  const [refreshKey, setRefreshKey] = useState(0);
  const [error, setError] = useState<string | null>(null);

  async function loadData(selectedFeeder = feeder) {
    setError(null);
    const healthy = await checkBackendHealth();
    setBackendOnline(healthy);
    if (!healthy) return;
    try {
      const data = await getTelemetry(selectedFeeder);
      const raw = Array.isArray(data) ? data : (data.items || data.records || data.telemetry || data.data || data.points || []);
      const normalized = raw.map((r: any, idx: number) => ({
        ...r,
        feeder_id: r.feeder_id || data.feeder_id || selectedFeeder,
        power_mw: r.active_power_mw ?? r.load_mw ?? null,
        label: r.timestamp ? String(r.timestamp).slice(11, 16) || String(r.timestamp) : `#${idx + 1}`,
      }));
      setRows(normalized.slice(-30));
    } catch (err: any) {
      setError(err.message || 'Failed to load telemetry');
    }
  }

  useEffect(() => {
    loadData(feeder); setRefreshKey((k) => k + 1);
  }, [feeder]);

  const latest = rows[rows.length - 1];

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 p-8">
      <div className="max-w-5xl mx-auto space-y-6">
        <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
          <div className="flex items-center gap-3">
            <Activity className="w-7 h-7 text-emerald-400" />
            <h1 className="text-2xl font-bold tracking-tight">GridFault</h1>
          </div>
          <div className="flex items-center gap-3">
            <select value={feeder} onChange={(e) => setFeeder(e.target.value)} className="text-xs px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-800 text-slate-100 cursor-pointer">
              {FEEDERS.map((f) => <option key={f} value={f}>{f}</option>)}
            </select>
            <button onClick={() => loadData(feeder)} className="flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-800 cursor-pointer">
              <RefreshCw className="w-3.5 h-3.5" />
              <span>Refresh</span>
            </button>
            <div className="flex items-center gap-2 text-sm px-3 py-1.5 rounded-full bg-slate-900 border border-slate-800">
              <Server className="w-4 h-4 text-slate-400" />
              <span>Backend:</span>
              <span className={backendOnline ? 'text-emerald-400 font-medium' : 'text-amber-400 font-medium'}>
                {backendOnline === null ? 'Checking...' : backendOnline ? 'Online' : 'Offline'}
              </span>
            </div>
          </div>
        </header>

        {error && (
          <div className="p-4 rounded-xl bg-rose-950/50 border border-rose-800 text-rose-200 text-sm">{error}</div>
        )}

        <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
          <div className="p-5 rounded-xl bg-slate-900 border border-slate-800">
            <div className="text-xs text-slate-400">Active Feeder</div>
            <div className="text-2xl font-bold mt-1 text-emerald-400">{latest?.feeder_id || feeder}</div>
          </div>
          <div className="p-5 rounded-xl bg-slate-900 border border-slate-800">
            <div className="text-xs text-slate-400">Latest Power (MW)</div>
            <div className="text-2xl font-bold mt-1">{latest?.power_mw != null ? Number(latest.power_mw).toFixed(2) : 'N/A'}</div>
          </div>
          <div className="p-5 rounded-xl bg-slate-900 border border-slate-800">
            <div className="text-xs text-slate-400">Health Score</div>
            <div className="text-2xl font-bold mt-1">{latest?.health_score != null ? Number(latest.health_score).toFixed(1) : 'N/A'}</div>
          </div>
          <div className="p-5 rounded-xl bg-slate-900 border border-slate-800">
            <div className="text-xs text-slate-400">Transformer Temp (°C)</div>
            <div className="text-2xl font-bold mt-1">{latest?.transformer_temp_c != null ? Number(latest.transformer_temp_c).toFixed(1) : 'N/A'}</div>
          </div>
        </div>

        <div className="p-6 rounded-xl bg-slate-900 border border-slate-800">
          <h2 className="font-semibold text-base mb-4">Active Power Trend (MW) — {feeder}</h2>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={rows}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="label" stroke="#94a3b8" tick={{ fontSize: 11 }} />
                <YAxis stroke="#94a3b8" tick={{ fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#1e293b' }} />
                <Line type="monotone" dataKey="power_mw" stroke="#34d399" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
        <SimulatorPanel feeder={feeder} onError={setError} onSimulated={() => setRefreshKey((k) => k + 1)} />
        <HistoryPanel refreshKey={refreshKey} />
      </div>
    </div>
  );
}
