import { useEffect, useMemo, useState } from 'react';
import { Activity, AlertTriangle, ShieldCheck, Upload, RefreshCw, Wifi, WifiOff, FileText, BarChart3, Server, Play, Pause, Square, Radio } from 'lucide-react';
import { ResponsiveContainer, PieChart, Pie, Cell, Tooltip, BarChart, Bar, XAxis, YAxis, CartesianGrid } from 'recharts';
import { apiClient } from './api/client';
import { CLASS_COLORS } from './constants';
import { StatCard } from './components/StatCard';
import { AlertBadge } from './components/AlertBadge';

type AnyObj = Record<string, any>;
const fmt = (n: number) => new Intl.NumberFormat().format(n || 0);
const pct = (n: number) => `${(n * 100).toFixed(2)}%`;

export default function App() {
  const [health, setHealth] = useState<AnyObj | null>(null);
  const [overview, setOverview] = useState<AnyObj | null>(null);
  const [metrics, setMetrics] = useState<AnyObj | null>(null);
  const [distribution, setDistribution] = useState<AnyObj[]>([]);
  const [importance, setImportance] = useState<AnyObj[]>([]);
  const [matrix, setMatrix] = useState<AnyObj | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [file, setFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadResult, setUploadResult] = useState<AnyObj | null>(null);
  const [uploadError, setUploadError] = useState('');
  const [replay, setReplay] = useState<AnyObj | null>(null);
  const [replayEvents, setReplayEvents] = useState<AnyObj[]>([]);
  const [selectedReplayEvent, setSelectedReplayEvent] = useState<AnyObj | null>(null);
  const [replayExplanation, setReplayExplanation] = useState<AnyObj | null>(null);
  const [explainingReplay, setExplainingReplay] = useState(false);
  const [explanationError, setExplanationError] = useState('');
  const [speed, setSpeed] = useState(2);
  const [replayFile, setReplayFile] = useState<File | null>(null);
  const [replayDataset, setReplayDataset] = useState<AnyObj | null>(null);
  const [replaySource, setReplaySource] = useState<"demo" | "uploaded">("demo");
  const [replayUploading, setReplayUploading] = useState(false);
  const [replayUploadError, setReplayUploadError] = useState("");
  const [mappingJson, setMappingJson] = useState("");
  const [ws, setWs] = useState<WebSocket | null>(null);

  const refresh = async () => {
    setLoading(true); setError('');
    const results = await Promise.allSettled([
      apiClient.getHealth(), apiClient.getOverview(), apiClient.getMetrics(),
      apiClient.getClassDistribution(), apiClient.getFeatureImportance(), apiClient.getConfusionMatrix(),
      apiClient.getReplayStatus(),
    ]);
    const [h, o, m, d, f, c, r] = results;
    if (h.status === 'fulfilled') setHealth(h.value as AnyObj); else setError('Backend is unreachable. Start the backend and refresh.');
    if (o.status === 'fulfilled') setOverview(o.value as AnyObj);
    if (m.status === 'fulfilled') setMetrics(m.value as AnyObj);
    if (d.status === 'fulfilled') setDistribution(((d.value as AnyObj).distribution || []));
    if (f.status === 'fulfilled') setImportance((f.value as AnyObj[]).slice(0, 10));
    if (c.status === 'fulfilled') setMatrix(c.value as AnyObj);
    if (r.status === 'fulfilled') {
      const status = r.value as AnyObj;
      setReplay(status);
      if (status.source === 'uploaded' && status.dataset_filename) {
        setReplaySource('uploaded');
        setReplayDataset({ filename: status.dataset_filename, row_count: status.dataset_rows, feature_count: 77, dataset_type: status.dataset_type });
      }
    }
    setLoading(false);
  };

  useEffect(() => { void refresh(); return () => { ws?.close(); }; }, []);
  useEffect(() => {
    if (!ws) return;
    ws.onmessage = (event) => {
      try {
        const item = JSON.parse(event.data);
        if (item.type === 'flow') {
          setReplayEvents(old => [item, ...old].slice(0, 200));
          if (item.stats) setReplay((r: AnyObj) => ({ ...r, ...item.stats, state: 'running' }));
        } else if (item.type === 'stopped') {
          setReplay((r: AnyObj) => ({ ...r, state: 'stopped' }));
        } else if (item.type === 'error') {
          setReplayEvents(old => [item, ...old].slice(0, 200));
        }
      } catch { /* Ignore malformed stream messages. */ }
    };
    return () => ws.close();
  }, [ws]);

  const replayHasData = Number(replay?.total || 0) > 0;
  const liveDistribution = useMemo(() => {
    const counts = replay?.class_counts || {};
    const total = Number(replay?.total || 0);
    return Object.entries(counts).map(([name, count]) => ({ class: name, count: Number(count), percentage: total ? Number((Number(count) / total * 100).toFixed(2)) : 0 })).sort((a, b) => b.count - a.count);
  }, [replay?.class_counts, replay?.total]);
  const shownDistribution = replayHasData && liveDistribution.length ? liveDistribution : distribution;
  const shownTotal = replayHasData ? Number(replay?.total || 0) : Number(overview?.total || 0);
  const shownBenign = replayHasData ? Number(replay?.benign || 0) : Number(overview?.benign || 0);
  const shownAttacks = replayHasData ? Number(replay?.attacks || 0) : Number(overview?.attacks || 0);
  const attackRate = replayHasData ? (Number(replay?.attack_rate || 0)) : (overview?.attack_rate ?? 0);
  const recentAlerts = replayHasData
    ? replayEvents.filter(e => e.type === 'flow' && e.prediction !== 'BENIGN').slice(0, 8).map(e => ({ flow_id: e.flow_id, confidence: e.confidence, class_name: e.prediction, features: e.features, class_id: e.class_id }))
    : (overview?.recent_alerts || []).slice(-8).reverse();
  const topFeatures = useMemo(() => importance.map(x => ({ ...x, short: String(x.feature).length > 24 ? `${String(x.feature).slice(0, 22)}…` : x.feature })), [importance]);
  const metricSet = metrics?.external_augmented;

  const upload = async () => {
    if (!file) return;
    setUploading(true); setUploadError(''); setUploadResult(null);
    try { const result = await apiClient.uploadCsv(file, mappingJson); setUploadResult(result as AnyObj); }
    catch (e) { setUploadError(e instanceof Error ? e.message : 'Upload failed'); }
    finally { setUploading(false); }
  };

  const loadReplayDataset = async () => {
    if (!replayFile) return;
    setReplayUploading(true); setReplayUploadError("");
    try {
      const result = await apiClient.uploadReplayCsv(replayFile, mappingJson);
      setReplayDataset(result as AnyObj);
      setReplaySource("uploaded");
      setReplayEvents([]);
    } catch (e) {
      setReplayUploadError(e instanceof Error ? e.message : "Could not load replay CSV");
    } finally { setReplayUploading(false); }
  };

  const explainReplayFlow = async (event: AnyObj) => {
    if (!event?.features || event.class_id === undefined) return;
    setSelectedReplayEvent(event);
    setReplayExplanation(null);
    setExplanationError('');
    setExplainingReplay(true);
    try {
      const result = await apiClient.explainFlow(event.features, Number(event.class_id));
      setReplayExplanation(result as unknown as AnyObj);
    } catch (e) {
      setExplanationError(e instanceof Error ? e.message : 'Could not calculate SHAP explanation');
    } finally { setExplainingReplay(false); }
  };

  const replayAction = async (action: 'start' | 'pause' | 'resume' | 'stop') => {
    try {
      if (action === 'start') { setReplayEvents([]); setSelectedReplayEvent(null); setReplayExplanation(null); await apiClient.startReplay(speed, replaySource); const socket = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.hostname}:8000/ws/replay`); setWs(socket); }
      if (action === 'pause') await apiClient.pauseReplay();
      if (action === 'resume') await apiClient.resumeReplay();
      if (action === 'stop') { await apiClient.stopReplay(); ws?.close(); setWs(null); }
      const status = await apiClient.getReplayStatus(); setReplay(status as AnyObj);
    } catch (e) { setError(e instanceof Error ? e.message : 'Replay action failed'); }
  };

  return <div className="app-shell">
    <aside className="sidebar">
      <div className="brand"><div className="brand-mark"><Activity size={21}/></div><div><strong>Sentinel<span>AI</span></strong><small>NETWORK DEFENSE</small></div></div>
      <div className="side-label">WORKSPACE</div><a className="nav active"><BarChart3 size={17}/> Overview</a><a className="nav" href="#analysis"><Activity size={17}/> Model analysis</a><a className="nav" href="#upload"><Upload size={17}/> CSV inspection</a><a className="nav" href="#replay"><Radio size={17}/> Live replay</a>
      <div className="sidebar-bottom"><div className="system-card"><span className="pulse-dot"/><div><b>Detection engine</b><small>{health?.model_loaded ? 'Model loaded' : 'Waiting for backend'}</small></div></div><small className="version">XAI NIDS · LOCAL INSTANCE</small></div>
    </aside>
    <main className="main-content">
      <header className="topbar"><div><div className="eyebrow">SECURITY OPERATIONS CENTER</div><h1>Network overview</h1></div><div className="top-actions"><span className={`connection ${health?.model_loaded ? 'online' : 'offline'}`}>{health?.model_loaded ? <Wifi size={14}/> : <WifiOff size={14}/>} {health?.model_loaded ? 'SYSTEM ONLINE' : 'SYSTEM OFFLINE'}</span><button className="icon-button" onClick={() => void refresh()} title="Refresh"><RefreshCw size={17}/></button></div></header>
      {error && <div className="error-banner"><AlertTriangle size={17}/>{error}</div>}
      <section className="stat-grid">
        <StatCard label="Flows analyzed" value={overview || replayHasData ? fmt(shownTotal) : '—'} subvalue={replayHasData ? 'Processed in current replay' : 'Held-out demonstration flows'} icon={<Activity size={18}/>} accentColor="cyan" loading={loading}/>
        <StatCard label="Benign traffic" value={overview || replayHasData ? fmt(shownBenign) : '—'} subvalue={replayHasData ? 'Current replay' : 'Classified as normal'} icon={<ShieldCheck size={18}/>} accentColor="green" loading={loading}/>
        <StatCard label="Detected attacks" value={overview || replayHasData ? fmt(shownAttacks) : '—'} subvalue={replayHasData ? 'Current replay' : 'Predicted non-benign flows'} icon={<AlertTriangle size={18}/>} accentColor="red" loading={loading}/>
        <StatCard label="Attack rate" value={overview || replayHasData ? pct(attackRate) : '—'} subvalue={replayHasData ? 'Current replay' : 'Within demo dataset'} icon={<BarChart3 size={18}/>} accentColor="yellow" loading={loading}/>
      </section>
      <section className="content-grid" id="analysis">
        <div className="panel wide-panel"><div className="panel-heading"><div><h2>Traffic classification</h2><p>{replayHasData ? `Predicted class distribution · ${replay?.source === 'uploaded' ? 'uploaded dataset' : 'built-in demo'}` : 'Predicted class distribution across the demo flow set'}</p></div><span className={`panel-tag ${replayHasData ? 'tag-live' : ''}`}>{replayHasData ? 'REPLAY DATA' : 'DEMO DATA'}</span></div>
          {shownDistribution.length ? <div className="chart-row"><div className="donut-wrap"><ResponsiveContainer width="100%" height={240}><PieChart><Pie data={shownDistribution} dataKey="count" nameKey="class" innerRadius={67} outerRadius={94} paddingAngle={2}>{shownDistribution.map((entry, i) => <Cell key={i} fill={CLASS_COLORS[entry.class] || '#64748b'}/>)}</Pie><Tooltip contentStyle={{background:'#101b2a',border:'1px solid #26384c',borderRadius:8,color:'#e5edf6'}}/></PieChart></ResponsiveContainer><div className="donut-center"><b>{fmt(shownTotal)}</b><small>{replayHasData ? 'REPLAY FLOWS' : 'TOTAL FLOWS'}</small></div></div><div className="legend-list">{shownDistribution.slice(0, 8).map((item, i) => <div className="legend-item" key={item.class}><span className="legend-dot" style={{background:CLASS_COLORS[item.class] || '#64748b'}}/><span className="legend-name">{item.class}</span><b>{fmt(item.count)}</b><small>{item.percentage}%</small></div>)}</div></div> : <div className="empty-state">{loading ? 'Loading traffic analytics…' : 'No analytics data available.'}</div>}
        </div>
        <div className="panel metric-panel"><div className="panel-heading"><div><h2>Model performance</h2><p>External-augmented model · reported test metrics</p></div></div>{metricSet ? <div className="metric-list">{[['Accuracy',metricSet.accuracy],['Balanced accuracy',metricSet.balanced_accuracy],['Macro F1',metricSet.macro_f1],['Weighted F1',metricSet.weighted_f1],['Macro PR-AUC',metricSet.macro_pr_auc]].map(([label,value]: any) => <div className="metric-row" key={label}><div><span>{label}</span><b>{Number(value).toFixed(4)}</b></div><div className="metric-track"><i style={{width:`${Math.max(0,Math.min(100,Number(value)*100))}%`}}/></div></div>)}</div> : <div className="empty-state">{loading ? 'Loading model metrics…' : 'Metrics unavailable.'}</div>}<p className="footnote">Metrics describe evaluation on CICIDS2017 test data; they do not establish performance on unseen networks.</p></div>
      </section>
      <section className="content-grid second-grid">
        <div className="panel"><div className="panel-heading"><div><h2>Global feature importance</h2><p>LightGBM split importance · top 10 features</p></div></div>{topFeatures.length ? <ResponsiveContainer width="100%" height={300}><BarChart data={topFeatures} layout="vertical" margin={{left:8,right:20,top:4,bottom:4}}><CartesianGrid stroke="#1c2b3d" horizontal={false}/><XAxis type="number" tick={{fill:'#8394a8',fontSize:11}} axisLine={false} tickLine={false}/><YAxis type="category" dataKey="short" width={145} tick={{fill:'#aebdce',fontSize:11}} axisLine={false} tickLine={false}/><Tooltip contentStyle={{background:'#101b2a',border:'1px solid #26384c',borderRadius:8}}/><Bar dataKey="importance" fill="#35b9c8" radius={[0,5,5,0]}/></BarChart></ResponsiveContainer> : <div className="empty-state">Feature importance unavailable.</div>}</div>
        <div className="panel"><div className="panel-heading"><div><h2>Recent detections</h2><p>{replayHasData ? 'Latest non-benign predictions from replay' : 'Latest non-benign predictions in demo set'}</p></div></div><div className="alert-list">{recentAlerts.map((a: AnyObj, i: number) => <button className="alert-row alert-row-button" key={`${a.flow_id}-${i}`} onClick={() => { const found = replayEvents.find(e => e.flow_id === a.flow_id); if (found) void explainReplayFlow(found); }} title={replayHasData ? 'Calculate SHAP explanation for this flow' : 'Select a replay flow to explain'}><span className="alert-icon"><AlertTriangle size={15}/></span><div className="alert-info"><b>Flow #{a.flow_id}</b><small>{(a.confidence*100).toFixed(1)}% confidence · {replayHasData ? 'click to explain' : 'demo prediction'}</small></div><AlertBadge className={a.class_name} size="sm"/></button>)}{!recentAlerts.length && <div className="empty-state">No detections to display.</div>}</div></div>
      </section>
      <section className="panel upload-panel" id="upload"><div className="panel-heading"><div><h2><Upload size={18}/> Inspect a CSV file</h2><p>Upload up to 500 rows. Known CICFlowMeter aliases are mapped automatically; unsupported features are never invented.</p></div><span className="panel-tag">BATCH INFERENCE</span></div><div className="upload-controls"><label className="file-picker"><FileText size={18}/><span>{file ? file.name : 'Choose a CSV file'}</span><input type="file" accept=".csv,text/csv" onChange={e => {setFile(e.target.files?.[0] || null);setUploadResult(null);setUploadError('');}}/></label><button className="primary-button" disabled={!file || uploading} onClick={() => void upload()}>{uploading ? 'Analyzing…' : 'Analyze file'}</button></div>{uploadError && <div className="error-text">{uploadError}</div>}{uploadResult && <div className="upload-summary"><div><small>ROWS ANALYZED</small><b>{fmt(uploadResult.row_count)}</b></div><div><small>DATASET FORMAT</small><b>{uploadResult.dataset_type || "CSV"}</b></div><div><small>BENIGN</small><b className="green-text">{fmt(uploadResult.benign)}</b></div><div><small>ATTACKS</small><b className="red-text">{fmt(uploadResult.attacks)}</b></div><div><small>ATTACK RATE</small><b>{pct(uploadResult.attack_rate)}</b></div><div className="distribution-chips">{(uploadResult.distribution || []).map((d: AnyObj) => <span key={d.class}><i style={{background:CLASS_COLORS[d.class] || '#64748b'}}/>{d.class}: {d.count}</span>)}</div></div>}</section>
      <section className="panel replay-panel" id="replay"><div className="panel-heading"><div><h2><Radio size={18}/> Traffic replay</h2><p>Replay a compatible CSV through the existing model, one flow at a time · not live packet capture</p></div><span className={`panel-tag ${replay?.state === 'running' ? 'tag-live' : ''}`}>{String(replay?.state || 'idle').toUpperCase()}</span></div><div className="replay-dataset-controls">
        <div className="replay-source-row"><label><input type="radio" name="replay-source" checked={replaySource === "demo"} onChange={() => setReplaySource("demo")} disabled={['running','paused'].includes(replay?.state)}/> Use built-in demo dataset</label><label><input type="radio" name="replay-source" checked={replaySource === "uploaded"} onChange={() => setReplaySource("uploaded")} disabled={!replayDataset || ['running','paused'].includes(replay?.state)}/> Use uploaded dataset {replayDataset ? `(${replayDataset.filename}, ${fmt(replayDataset.row_count)} rows)` : "(not loaded)"}</label></div>
        <div className="upload-controls replay-upload-controls"><label className="file-picker"><FileText size={18}/><span>{replayFile ? replayFile.name : "Choose a CSV for replay (up to 100,000 rows)"}</span><input type="file" accept=".csv,text/csv" disabled={['running','paused'].includes(replay?.state)} onChange={e => {setReplayFile(e.target.files?.[0] || null);setReplayDataset(null);setReplaySource("demo");setReplayUploadError("");}}/></label><button className="secondary-button" disabled={!replayFile || replayUploading || ['running','paused'].includes(replay?.state)} onClick={() => void loadReplayDataset()}>{replayUploading ? "Loading…" : "Load for replay"}</button></div>
        <details className="mapping-details"><summary>Advanced: manual column mapping (optional)</summary><p>Use JSON pairs in the form source column → exact model feature. Example: <code>{'{"Dst Port":"Destination Port"}'}</code>. Only use mappings with equivalent meanings and units.</p><textarea value={mappingJson} onChange={e => setMappingJson(e.target.value)} placeholder='{"Dst Port":"Destination Port"}' rows={3}/></details>
        {replayUploadError && <div className="error-text">{replayUploadError}</div>}
        {replayDataset && <div className="replay-dataset-note">Loaded {replayDataset.filename}: {fmt(replayDataset.row_count)} rows · {replayDataset.feature_count} model features · detected: {replayDataset.dataset_type || "compatible CSV"}. Choose “Use uploaded dataset” to replay it.</div>}
      </div>
      <div className="replay-controls"><label>Speed <select value={speed} onChange={e => setSpeed(Number(e.target.value))}><option value={1}>1 flow/sec</option><option value={2}>2 flows/sec</option><option value={5}>5 flows/sec</option><option value={10}>10 flows/sec</option></select></label><div className="button-group"><button onClick={() => void replayAction('start')} disabled={replay?.state === 'running' || (replaySource === 'uploaded' && !replayDataset)}><Play size={15}/> Start</button><button onClick={() => void replayAction(replay?.state === 'paused' ? 'resume' : 'pause')} disabled={!['running','paused'].includes(replay?.state)}><Pause size={15}/> {replay?.state === 'paused' ? 'Resume' : 'Pause'}</button><button onClick={() => void replayAction('stop')} disabled={!['running','paused'].includes(replay?.state)}><Square size={14}/> Stop</button></div></div><div className="replay-source-label">Current source: <b>{replaySource === "uploaded" ? replayDataset?.filename || "Uploaded CSV" : "demo_flows.csv"}</b></div><div className="replay-stats"><div><small>PROCESSED</small><b>{fmt(replay?.total || 0)}</b></div><div><small>BENIGN</small><b className="green-text">{fmt(replay?.benign || 0)}</b></div><div><small>ATTACKS</small><b className="red-text">{fmt(replay?.attacks || 0)}</b></div></div><div className="event-list">{replayEvents.map((event,i) => <div className={`event-row ${selectedReplayEvent?.flow_id === event.flow_id ? 'event-row-selected' : ''}`} key={`${event.flow_id}-${i}`}><span className="event-time">{new Date(event.timestamp).toLocaleTimeString()}</span><b>#{event.flow_id}</b><AlertBadge className={event.prediction} size="sm"/><span className="event-confidence">{(event.confidence*100).toFixed(1)}%</span><button className="explain-button" onClick={() => void explainReplayFlow(event)}>Explain</button></div>)}{!replayEvents.length && <div className="empty-state compact">Start replay to see simulated flow events.</div>}</div><div className="replay-explanation"><div className="panel-heading"><div><h2>Why was this flow classified this way?</h2><p>{selectedReplayEvent ? `Flow #${selectedReplayEvent.flow_id} · ${selectedReplayEvent.prediction}` : 'Select a replay flow and calculate its SHAP explanation'}</p></div><span className="panel-tag">LOCAL SHAP</span></div>{explainingReplay && <div className="empty-state compact">Calculating SHAP values for this flow…</div>}{explanationError && <div className="error-text">{explanationError}</div>}{replayExplanation && <><div className="explanation-summary"><b>{replayExplanation.class_name}</b><span>Model prediction explanation · raw LightGBM SHAP contributions</span></div><div className="shap-columns"><div><h3>Pushes towards prediction</h3>{(replayExplanation.top_positive || []).slice(0,5).map((c: AnyObj) => <div className="shap-row positive" key={c.feature}><span title={c.description || c.feature}>{c.feature}</span><b>+{Number(c.value).toExponential(3)}</b><small>value: {Number(c.raw_value).toPrecision(4)}</small></div>)}{!replayExplanation.top_positive?.length && <small className="muted">No positive contributors in top results.</small>}</div><div><h3>Pushes away from prediction</h3>{(replayExplanation.top_negative || []).slice(0,5).map((c: AnyObj) => <div className="shap-row negative" key={c.feature}><span title={c.description || c.feature}>{c.feature}</span><b>{Number(c.value).toExponential(3)}</b><small>value: {Number(c.raw_value).toPrecision(4)}</small></div>)}{!replayExplanation.top_negative?.length && <small className="muted">No negative contributors in top results.</small>}</div></div><p className="shap-note">SHAP values show how each feature moves the model output for this predicted class. They are not causal explanations or probability percentages.</p></>}{!replayExplanation && !explainingReplay && !explanationError && <div className="empty-state compact">Choose “Explain” beside any replayed flow to see its feature contributions.</div>}</div></section>
      <footer>SentinelAI · Explainable Network Intrusion Detection <span>Local dashboard · Model artifacts remain on this machine</span></footer>
    </main>
  </div>;
}
