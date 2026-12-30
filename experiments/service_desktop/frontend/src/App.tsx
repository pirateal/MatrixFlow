import { useCallback, useEffect, useState, type FormEvent } from "react";

type Worker = {
  worker_id: string;
  display_name: string;
  architecture: string;
  state: string;
  capabilities: Record<string, unknown>;
  telemetry?: Record<string, unknown>;
  heartbeat_age_seconds?: number;
  registered_at: string;
  last_seen_at: string;
  mux_connected?: boolean;
};

type Summary = {
  registered_workers: number;
  online_workers: number;
  reported_cpu_count: number;
  reported_ram_total_mb: number;
};

type Service = { service_id: string; worker_id: string; worker_state: string; state: string; model_count: number; models: Array<{ name: string; size_bytes: number }>; heartbeat_age_seconds: number };
type Model = { model: string; worker_id: string; size_bytes: number; worker_state: string; ollama_state: string; available: boolean; mux_connected: boolean };

type NetworkStatus = {
  mux_enabled: boolean;
  listener_state: string;
  transport: string;
  tls_minimum_version: string;
  negotiated_tls_versions: string[];
  listener_port: number | null;
  connected_workers: string[];
  connected_count: number;
  max_concurrent_open_streams_per_session: number;
  controller_routes: string[];
  worker_services: string[];
  routing_mode: string;
  peer_route_services: string[];
  active_peer_routes: number;
  peer_routes_opened: number;
  peer_routes_completed: number;
  peer_routes_failed: number;
  peer_route_bytes_source_to_target: number;
  peer_route_bytes_target_to_source: number;
  peer_route_last_duration_seconds: number;
  max_concurrent_peer_routes: number;
  max_peer_routes_per_source: number;
};

type SharedFile = { file_id: string; name: string; size_bytes: number; sha256: string; created_at: string };
type FileQuota = { used_bytes: number; quota_bytes: number; max_file_bytes: number };

type Job = {
  job_id: string;
  job_type: string;
  payload?: Record<string, unknown>;
  status: string;
  assigned_worker_id?: string | null;
  requested_worker_id?: string | null;
  attempts: number;
  max_attempts: number;
  result?: Record<string, unknown> | null;
  error?: string | null;
  resource_file_ids?: string[];
  created_at: string;
};

const apps = [
  ["⌂", "Home", "overview", "Available"],
  ["▦", "Machines", "machines", "Available"],
  ["✧", "AI Laboratory", "planned-ai", "Available · Authenticated worker models"],
  ["◎", "Agent Swarm", "planned-agents", "Planned · Stage 3"],
  ["⌁", "Network Manager", "planned-network", "Available · TLS 1.3 Mux + peer routes"],
  ["▣", "Remote Desktop", "planned-desktop", "Planned · Stage 6"],
  ["⌘", "Development Studio", "planned-development", "Planned · Stage 4"],
  ["▤", "Compute Laboratory", "planned-compute", "Available · Distributed jobs"],
  ["⇄", "Automation", "planned-automation", "Planned · Stage 5"],
  ["▧", "Shared Files", "planned-files", "Available · Stage 2.2"],
  ["⌕", "Search & Research", "planned-search", "Planned · Stage 6"],
  ["▥", "Database Explorer", "planned-database", "Planned · Stage 1+"],
  ["◷", "Monitoring", "planned-monitoring", "Stage 2 · Live worker metrics"],
  ["⚙", "Service Manager", "planned-services", "Available · Local service discovery"]
];

export default function App() {
  const [page, setPage] = useState("overview");
  const [authenticated, setAuthenticated] = useState(false);
  const [csrf, setCsrf] = useState("");
  const [password, setPassword] = useState("");
  const [loginError, setLoginError] = useState("");
  const [workers, setWorkers] = useState<Worker[]>([]);
  const [networkStatus, setNetworkStatus] = useState<NetworkStatus>({
    mux_enabled: false, listener_state: "UNKNOWN", transport: "MatrixFlow Mux over TLS",
    tls_minimum_version: "TLSv1.3", negotiated_tls_versions: [], listener_port: null,
    connected_workers: [], connected_count: 0, max_concurrent_open_streams_per_session: 64,
    controller_routes: ["service_desktop_api"], worker_services: ["ollama_api"], routing_mode: "controller-relayed",
    peer_route_services: ["matrixflow_echo", "ollama_api"], active_peer_routes: 0, peer_routes_opened: 0,
    peer_routes_completed: 0, peer_routes_failed: 0, peer_route_bytes_source_to_target: 0,
    peer_route_bytes_target_to_source: 0, peer_route_last_duration_seconds: 0,
    max_concurrent_peer_routes: 128, max_peer_routes_per_source: 16
  });
  const [summary, setSummary] = useState<Summary>({ registered_workers: 0, online_workers: 0, reported_cpu_count: 0, reported_ram_total_mb: 0 });
  const [jobs, setJobs] = useState<Job[]>([]);
  const [services, setServices] = useState<Service[]>([]);
  const [models, setModels] = useState<Model[]>([]);
  const [sharedFiles, setSharedFiles] = useState<SharedFile[]>([]);
  const [fileQuota, setFileQuota] = useState<FileQuota>({ used_bytes: 0, quota_bytes: 1073741824, max_file_bytes: 67108864 });
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [selectedResourceIds, setSelectedResourceIds] = useState<string[]>([]);
  const [fileBusy, setFileBusy] = useState(false);
  const [selectedModel, setSelectedModel] = useState("");
  const [prompt, setPrompt] = useState("");
  const [chatResponse, setChatResponse] = useState("");
  const [chatBusy, setChatBusy] = useState(false);
  const [jobType, setJobType] = useState("matrixflow.cpu_primes");
  const [jobInput, setJobInput] = useState("100000");
  const [fp4Mode, setFp4Mode] = useState("alu4");
  const [fp4ShardCount, setFp4ShardCount] = useState("4");
  const [networkProbeSource, setNetworkProbeSource] = useState("");
  const [networkProbeTarget, setNetworkProbeTarget] = useState("");
  const [networkProbeBytes, setNetworkProbeBytes] = useState("262144");
  const [networkProbeBusy, setNetworkProbeBusy] = useState(false);
  const [networkMeshBusy, setNetworkMeshBusy] = useState(false);
  const [loading, setLoading] = useState(true);
  const [notice, setNotice] = useState("");

  const loadWorkers = useCallback(async () => {
    const response = await fetch("/api/v1/workers", { credentials: "same-origin" });
    if (!response.ok) throw new Error("Could not load worker inventory");
    const data = await response.json();
    setWorkers(data.workers ?? []);
    const metrics = await fetch("/api/v1/metrics/summary", { credentials: "same-origin" });
    if (metrics.ok) setSummary(await metrics.json());
  }, []);

  const loadNetwork = useCallback(async () => {
    const response = await fetch("/api/v1/network/status", { credentials: "same-origin" });
    if (!response.ok) throw new Error("Could not load network transport status");
    setNetworkStatus(await response.json());
  }, []);

  const loadModels = useCallback(async () => {
    const response = await fetch("/api/v1/models", { credentials: "same-origin" });
    if (!response.ok) throw new Error("Could not load worker model inventory");
    const data = await response.json();
    const nextModels = data.models ?? [];
    setModels(nextModels);
    setSelectedModel((current) => current || nextModels.find((item: Model) => item.available)?.model || nextModels[0]?.model || "");
  }, []);

  const loadServices = useCallback(async () => {
    const response = await fetch("/api/v1/services", { credentials: "same-origin" });
    if (!response.ok) throw new Error("Could not load service inventory");
    const data = await response.json();
    setServices(data.services ?? []);
  }, []);

  const loadFiles = useCallback(async () => {
    const response = await fetch("/api/v1/files", { credentials: "same-origin" });
    if (!response.ok) throw new Error("Could not load shared files");
    const data = await response.json();
    setSharedFiles(data.files ?? []);
    setFileQuota({ used_bytes: data.used_bytes ?? 0, quota_bytes: data.quota_bytes ?? 1073741824, max_file_bytes: data.max_file_bytes ?? 67108864 });
  }, []);

  const loadJobs = useCallback(async () => {
    const response = await fetch("/api/v1/jobs", { credentials: "same-origin" });
    if (!response.ok) throw new Error("Could not load distributed jobs");
    const data = await response.json();
    setJobs(data.jobs ?? []);
  }, []);

  useEffect(() => {
    fetch("/api/v1/session", { credentials: "same-origin" })
      .then((r) => r.json())
      .then(async (data) => {
        setAuthenticated(Boolean(data.authenticated));
        setCsrf(data.csrf_token ?? "");
        if (data.authenticated) { await loadWorkers(); await loadNetwork(); await loadJobs(); await loadServices(); await loadModels(); await loadFiles(); }
      })
      .catch(() => setNotice("Controller API is not reachable. Check the local deployment."))
      .finally(() => setLoading(false));
  }, [loadWorkers, loadNetwork, loadJobs, loadServices, loadModels, loadFiles]);

  useEffect(() => {
    if (!authenticated) return;
    const timer = window.setInterval(() => {
      loadWorkers().catch(() => setNotice("Live worker refresh failed."));
      loadNetwork().catch(() => setNotice("Network transport refresh failed."));
      loadJobs().catch(() => setNotice("Job list refresh failed."));
      loadServices().catch(() => setNotice("Service inventory refresh failed."));
      loadModels().catch(() => setNotice("Model inventory refresh failed."));
      if (page === "planned-files" || page === "planned-compute") loadFiles().catch(() => setNotice("Shared file refresh failed."));
    }, 15000);
    return () => window.clearInterval(timer);
  }, [authenticated, loadWorkers, loadNetwork, loadJobs, loadServices, loadModels, loadFiles, page]);

  async function login(event: FormEvent) {
    event.preventDefault();
    setLoginError("");
    const response = await fetch("/api/v1/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      credentials: "same-origin",
      body: JSON.stringify({ password })
    });
    if (!response.ok) {
      setLoginError("Login failed. Check the operator password.");
      return;
    }
    const data = await response.json();
    setCsrf(data.csrf_token);
    setAuthenticated(true);
    setPassword("");
    await loadWorkers();
    await loadNetwork();
    await loadJobs();
    await loadServices();
    await loadModels();
    await loadFiles();
  }

  async function logout() {
    await fetch("/api/v1/auth/logout", {
      method: "POST",
      headers: { "X-CSRF-Token": csrf },
      credentials: "same-origin"
    });
    setAuthenticated(false);
    setCsrf("");
    setWorkers([]);
    setNetworkStatus({
      mux_enabled: false, listener_state: "UNKNOWN", transport: "MatrixFlow Mux over TLS",
      tls_minimum_version: "TLSv1.3", negotiated_tls_versions: [], listener_port: null,
      connected_workers: [], connected_count: 0, max_concurrent_open_streams_per_session: 64,
      controller_routes: ["service_desktop_api"], worker_services: ["ollama_api"], routing_mode: "controller-relayed",
      peer_route_services: ["matrixflow_echo", "ollama_api"], active_peer_routes: 0, peer_routes_opened: 0,
      peer_routes_completed: 0, peer_routes_failed: 0, peer_route_bytes_source_to_target: 0,
      peer_route_bytes_target_to_source: 0, peer_route_last_duration_seconds: 0,
      max_concurrent_peer_routes: 128, max_peer_routes_per_source: 16
    });
    setJobs([]);
    setServices([]);
    setModels([]);
    setSharedFiles([]);
    setSelectedFile(null);
    setChatResponse("");
    setSummary({ registered_workers: 0, online_workers: 0, reported_cpu_count: 0, reported_ram_total_mb: 0 });
    setPage("overview");
  }

  async function submitJob() {
    try {
      let payload: Record<string, unknown> = {};
      if (jobType === "matrixflow.cpu_primes") payload = { limit: Number(jobInput) };
      if (jobType === "matrixflow.sha256") payload = { data: jobInput };
      if (jobType === "matrixflow.fp4_shard") payload = { start: 0, count: Number(jobInput), seed: 1, repetitions: 1, mode: fp4Mode };
      const isFp4Batch = jobType === "matrixflow.fp4_shard";
      const endpoint = isFp4Batch ? "/api/v1/jobs/fp4-batches" : "/api/v1/jobs";
      const body = isFp4Batch
        ? { total_count: Number(jobInput), shard_count: Number(fp4ShardCount), seed: 1, repetitions: 1, mode: fp4Mode, max_attempts: 3 }
        : { job_type: jobType, payload, resource_file_ids: jobType === "matrixflow.resource_verify" ? selectedResourceIds : [], max_attempts: 3 };
      const response = await fetch(endpoint, {
        method: "POST",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json", "X-CSRF-Token": csrf },
        body: JSON.stringify(body)
      });
      if (!response.ok) throw new Error((await response.json()).detail ?? "Job submission failed");
      await loadJobs();
      setNotice(isFp4Batch ? "FP4 batch split into " + fp4ShardCount + " independent shards for distributed workers." : "Distributed job submitted to the persistent queue.");
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "Job submission failed.");
    }
  }


  async function submitNetworkProbe() {
    const capable = workers.filter((worker) =>
      worker.mux_connected && Array.isArray(worker.capabilities.peer_services)
      && worker.capabilities.peer_services.includes("matrixflow_echo")
    );
    const source = networkProbeSource || capable[0]?.worker_id || "";
    const target = networkProbeTarget || capable.find((worker) => worker.worker_id !== source)?.worker_id || "";
    if (!source || !target || source === target) {
      setNotice("A network probe needs two connected workers with peer-route capability.");
      return;
    }
    setNetworkProbeBusy(true);
    try {
      const response = await fetch("/api/v1/jobs/network-probes", {
        method: "POST",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json", "X-CSRF-Token": csrf },
        body: JSON.stringify({
          source_worker_id: source,
          target_worker_id: target,
          byte_count: Number(networkProbeBytes),
          seed: 1
        })
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail ?? "Network probe submission failed");
      await loadJobs();
      setNotice("Worker-to-worker network probe queued on " + source + " → " + target + " (" + networkProbeBytes + " bytes).");
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "Network probe submission failed.");
    } finally {
      setNetworkProbeBusy(false);
    }
  }

  async function submitNetworkMeshProbe() {
    const capable = peerCapableWorkers;
    if (capable.length < 2 || capable.length > 9) {
      setNotice("A full mesh requires 2–9 connected workers advertising peer-route capability.");
      return;
    }
    setNetworkMeshBusy(true);
    try {
      const response = await fetch("/api/v1/jobs/network-mesh-probes", {
        method: "POST",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json", "X-CSRF-Token": csrf },
        body: JSON.stringify({
          worker_ids: capable.map((worker) => worker.worker_id),
          byte_count: Number(networkProbeBytes),
          seed: 1
        })
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail ?? "Full mesh test submission failed");
      await loadJobs();
      setNotice(
        "Full mesh " + data.mesh_run_id + " queued: " + data.directed_route_count
        + " directed routes across " + data.worker_count + " workers."
      );
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "Full mesh test submission failed.");
    } finally {
      setNetworkMeshBusy(false);
    }
  }

  async function submitChat() {
    if (!selectedModel || !prompt.trim()) return;
    setChatBusy(true);
    setChatResponse("");
    try {
      const response = await fetch("/api/v1/ai/chat/completions", {
        method: "POST",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json", "X-CSRF-Token": csrf },
        body: JSON.stringify({
          model: selectedModel,
          messages: [{ role: "user", content: prompt }],
          max_tokens: 512,
          temperature: 0.7
        })
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail ?? "Model request failed");
      setChatResponse(data.choices?.[0]?.message?.content ?? "The model returned no text.");
      setNotice("Response received from " + (data.matrixflow_worker_id ?? "worker") + ".");
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "Model request failed.");
    } finally {
      setChatBusy(false);
    }
  }

  async function uploadSharedFile() {
    if (!selectedFile) return;
    setFileBusy(true);
    try {
      const response = await fetch("/api/v1/files?name=" + encodeURIComponent(selectedFile.name), {
        method: "POST", credentials: "same-origin",
        headers: { "Content-Type": "application/octet-stream", "X-CSRF-Token": csrf },
        body: selectedFile
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.detail ?? "File upload failed");
      const uploadedName = selectedFile.name;
      setSelectedFile(null);
      const picker = document.getElementById("shared-file-picker") as HTMLInputElement | null;
      if (picker) picker.value = "";
      await loadFiles();
      setNotice("Uploaded " + uploadedName + " · SHA-256 " + data.sha256);
    } catch (error) { setNotice(error instanceof Error ? error.message : "File upload failed."); }
    finally { setFileBusy(false); }
  }

  async function downloadSharedFile(file: SharedFile) {
    try {
      const response = await fetch("/api/v1/files/" + encodeURIComponent(file.file_id), { credentials: "same-origin" });
      if (!response.ok) throw new Error("File download failed");
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a"); anchor.href = url; anchor.download = file.name; anchor.click();
      URL.revokeObjectURL(url);
      setNotice("Downloaded " + file.name + ". Verify SHA-256: " + file.sha256);
    } catch (error) { setNotice(error instanceof Error ? error.message : "File download failed."); }
  }

  async function deleteSharedFile(file: SharedFile) {
    if (!window.confirm("Delete " + file.name + " from shared storage? This cannot be undone.")) return;
    try {
      const response = await fetch("/api/v1/files/" + encodeURIComponent(file.file_id), { method: "DELETE", credentials: "same-origin", headers: { "X-CSRF-Token": csrf } });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.detail ?? "File deletion failed");
      await loadFiles(); setNotice("Deleted " + file.name + ".");
    } catch (error) { setNotice(error instanceof Error ? error.message : "File deletion failed."); }
  }

  async function refresh() {
    try {
      await loadWorkers();
      await loadNetwork();
      await loadJobs();
      await loadServices();
      await loadModels();
      await loadFiles();
      setNotice("Worker, network, service, model, file and job inventory refreshed.");
    } catch {
      setNotice("Worker inventory refresh failed.");
    }
  }

  if (loading) return <div className="loading">Starting MatrixFlow Service Desktop…</div>;

  if (!authenticated) {
    return <main className="login-screen">
      <form className="login-card" onSubmit={login}>
        <div className="brand-mark">MF</div>
        <p className="eyebrow">MATRIXFLOW · SERVICE DESKTOP</p>
        <h1>Welcome back</h1>
        <p className="muted">Sign in to your private control plane.</p>
        <label htmlFor="password">Operator password</label>
        <input id="password" type="password" value={password} onChange={(e) => setPassword(e.target.value)} autoComplete="current-password" required />
        {loginError && <p className="error">{loginError}</p>}
        <button className="primary full" type="submit">Sign in</button>
        <p className="tiny muted">Stage 2 worker presence · Cloudflare Access is configured separately.</p>
      </form>
    </main>;
  }

  const selected = apps.find((item) => item[2] === page);
  const fp4Batches = jobs.reduce<Record<string, { total: number; succeeded: number; failed: number; running: number }>>((groups, job) => {
    const batchId = String(job.payload?.batch_id ?? "");
    if (!batchId) return groups;
    const group = groups[batchId] ?? { total: 0, succeeded: 0, failed: 0, running: 0 };
    group.total += 1;
    if (job.status === "SUCCEEDED") group.succeeded += 1;
    else if (job.status === "FAILED") group.failed += 1;
    else if (job.status === "RUNNING") group.running += 1;
    groups[batchId] = group;
    return groups;
  }, {});
  const peerCapableWorkers = workers.filter((worker) =>
    worker.mux_connected && Array.isArray(worker.capabilities.peer_services)
    && worker.capabilities.peer_services.includes("matrixflow_echo")
  );
  const effectiveProbeSource = networkProbeSource || peerCapableWorkers[0]?.worker_id || "";
  const peerTargets = peerCapableWorkers.filter((worker) => worker.worker_id !== effectiveProbeSource);
  const effectiveProbeTarget = networkProbeTarget && networkProbeTarget !== effectiveProbeSource
    ? networkProbeTarget : peerTargets[0]?.worker_id || "";
  const meshJobs = jobs.filter((job) =>
    job.job_type === "matrixflow.network_probe"
    && typeof job.payload?.mesh_run_id === "string"
  );
  const latestMeshId = meshJobs[0] ? String(meshJobs[0].payload?.mesh_run_id) : "";
  const latestMeshJobs = latestMeshId
    ? meshJobs.filter((job) => job.payload?.mesh_run_id === latestMeshId)
    : [];
  const latestMeshCounts = latestMeshJobs.reduce((counts, job) => {
    counts.total += 1;
    if (job.status === "SUCCEEDED") counts.succeeded += 1;
    else if (job.status === "FAILED") counts.failed += 1;
    else if (job.status === "RUNNING") counts.running += 1;
    else counts.pending += 1;
    return counts;
  }, { total: 0, succeeded: 0, failed: 0, running: 0, pending: 0 });

  return <div className="desktop">
    <header className="topbar">
      <div className="brand"><span className="brand-mark small-mark">MF</span><span>MATRIXFLOW <small>SERVICE DESKTOP</small></span></div>
      <div className="top-actions"><span className="status-dot" /> Controller connected <button className="ghost" onClick={logout}>Sign out</button></div>
    </header>
    <div className="layout">
      <aside className="sidebar">
        <p className="eyebrow">WORKSPACE</p>
        {apps.map(([icon, label, key, state]) => <button key={key} className={page === key ? "nav-item active" : "nav-item"} onClick={() => setPage(key)}>
          <span className="nav-icon">{icon}</span><span>{label}</span>
          {state !== "Available" && <span className="planned-dot" title={state}>·</span>}
        </button>)}
        <div className="sidebar-bottom"><span className="status-dot" /> Stage 2 · Worker presence</div>
      </aside>
      <main className="content">
        {notice && <div className="notice" onClick={() => setNotice("")}>{notice} <span>×</span></div>}
        {page === "overview" && <>
          <div className="page-heading"><div><p className="eyebrow">CONTROL CENTRE</p><h1>Good to see you.</h1><p className="muted">Your distributed workstation, ready to grow.</p></div><span className="tag">STAGE 2 · WORKER PRESENCE</span></div>
          <div className="metric-grid">
            <Metric label="Registered machines" value={String(summary.registered_workers)} detail="Controller inventory" />
            <Metric label="Online machines" value={String(summary.online_workers)} detail="Heartbeat confirmed" />
            <Metric label="Reported CPU cores" value={String(summary.reported_cpu_count)} detail="From online workers" />
            <Metric label="Reported RAM" value={(summary.reported_ram_total_mb / 1024).toFixed(1) + " GiB"} detail="Online worker inventory" />
          </div>
          <section className="panel"><div className="panel-heading"><div><h2>Workspace applications</h2><p className="muted">Applications are enabled as their backend stages are completed.</p></div></div><div className="app-grid">
            {apps.slice(0, 8).map(([icon, label, key, state]) => <button key={key} className="app-tile" onClick={() => setPage(key)}><span className="app-icon">{icon}</span><strong>{label}</strong><small>{state}</small></button>)}
          </div></section>
          <section className="panel"><div className="panel-heading"><div><h2>System status</h2><p className="muted">Live controller and worker telemetry</p></div></div><div className="status-list"><div><span>Operator session</span><b className="good">Authenticated</b></div><div><span>Controller API</span><b className="good">Connected</b></div><div><span>Persistent database</span><b>Configured by deployment</b></div><div><span>Worker fabric</span><b>{summary.online_workers} online · {summary.registered_workers - summary.online_workers} not online</b></div></div></section>
        </>}
        {page === "planned-network" && <><div className="page-heading"><div><p className="eyebrow">PRIVATE WORKER TRANSPORT</p><h1>Network Manager</h1><p className="muted">Live status for the persistent controller-routed TLS 1.3 Mux fabric.</p></div><button className="primary" onClick={refresh}>↻ Refresh</button></div>
          <div className="metric-grid">
            <Metric label="Mux listener" value={networkStatus.mux_enabled ? networkStatus.listener_state : "DISABLED"} detail={networkStatus.mux_enabled ? "TCP " + networkStatus.listener_port : "Enable MATRIXFLOW_MUX_ENABLED on the controller"} />
            <Metric label="Connected Mux workers" value={String(networkStatus.connected_count)} detail={summary.registered_workers + " registered worker(s)"} />
            <Metric label="Transport security" value={networkStatus.negotiated_tls_versions.length ? networkStatus.negotiated_tls_versions.join(", ") : networkStatus.tls_minimum_version + " minimum"} detail="Worker certificate validation and individual HMAC identity proof" />
            <Metric label="Routing" value="Controller relay" detail="Outbound persistent worker connections" />
            <Metric label="Active peer routes" value={String(networkStatus.active_peer_routes)} detail={networkStatus.peer_routes_opened + " opened · " + networkStatus.peer_routes_completed + " completed · " + networkStatus.peer_routes_failed + " failed"} />
            <Metric label="Peer-route traffic" value={formatBytes(networkStatus.peer_route_bytes_source_to_target + networkStatus.peer_route_bytes_target_to_source)} detail={formatBytes(networkStatus.peer_route_bytes_source_to_target) + " outbound · " + formatBytes(networkStatus.peer_route_bytes_target_to_source) + " returned"} />
          </div>
          <section className="panel"><div className="panel-heading"><div><h2>Worker link status</h2><p className="muted">Heartbeat and Mux session are reported separately. A heartbeat alone does not mean the Mux data path is connected.</p></div></div>
            {workers.length === 0 ? <p className="muted">No workers registered. Enroll Ubuntu x86-64 or ARM64 machines with the worker daemon.</p> : <div className="status-list">{workers.map((worker) => <div key={worker.worker_id}><span><b>{worker.display_name}</b><small className="muted"> · {worker.worker_id} · {worker.architecture} · heartbeat {worker.heartbeat_age_seconds ?? "—"}s</small></span><b>{worker.mux_connected ? "MUX LINK UP" : worker.state === "ONLINE" ? "HEARTBEAT ONLY" : worker.state}</b></div>)}</div>}
          </section>
          <section className="panel"><h2>Worker-to-worker route test</h2>
            <p className="muted">Queue a bounded integrity probe on one source worker. It opens a named Mux route through the controller to the target worker and verifies the returned bytes and SHA-256.</p>
            {peerCapableWorkers.length < 2 ? <p className="muted">Two online workers with a live Mux session and peer-route capability are required. The updated worker daemon advertises this after reconnecting.</p> : <>
              <div className="status-list">
                <div><label htmlFor="network-probe-source">Source worker</label><select id="network-probe-source" value={effectiveProbeSource} onChange={(event) => { setNetworkProbeSource(event.target.value); setNetworkProbeTarget(""); }}>{peerCapableWorkers.map((worker) => <option key={worker.worker_id} value={worker.worker_id}>{worker.worker_id} · {worker.architecture}</option>)}</select></div>
                <div><label htmlFor="network-probe-target">Target worker</label><select id="network-probe-target" value={effectiveProbeTarget} onChange={(event) => setNetworkProbeTarget(event.target.value)}>{peerTargets.map((worker) => <option key={worker.worker_id} value={worker.worker_id}>{worker.worker_id} · {worker.architecture}</option>)}</select></div>
                <div><label htmlFor="network-probe-bytes">Payload bytes (1–1,048,576)</label><input id="network-probe-bytes" type="number" min="1" max="1048576" value={networkProbeBytes} onChange={(event) => setNetworkProbeBytes(event.target.value)} /></div>
              </div>
              <button className="primary" disabled={networkProbeBusy || !effectiveProbeSource || !effectiveProbeTarget || Number(networkProbeBytes) < 1 || Number(networkProbeBytes) > 1048576} onClick={submitNetworkProbe}>{networkProbeBusy ? "Queueing route test…" : "Run worker-to-worker integrity test"}</button>
              <div className="divider-line" />
              <h3>Full worker mesh</h3>
              <p className="muted">Test every direction between all connected peer-capable workers. For n workers, MatrixFlow queues n × (n − 1) source-pinned route jobs. Maximum nine workers per run.</p>
              <button className="primary" disabled={networkMeshBusy || peerCapableWorkers.length > 9 || Number(networkProbeBytes) < 1 || Number(networkProbeBytes) > 1048576} onClick={submitNetworkMeshProbe}>
                {networkMeshBusy ? "Queueing full mesh…" : "Run full directed mesh test (" + (peerCapableWorkers.length * Math.max(0, peerCapableWorkers.length - 1)) + " routes)"}
              </button>
            </>}
            {latestMeshJobs.length > 0 && <div className="mesh-run">
              <h3>Latest full-mesh run</h3>
              <p className="tiny muted">{latestMeshId}</p>
              <div className="mesh-summary">
                <span>{latestMeshCounts.succeeded}/{latestMeshCounts.total} successful</span>
                <span>{latestMeshCounts.running} running</span>
                <span>{latestMeshCounts.pending} pending</span>
                <span>{latestMeshCounts.failed} failed</span>
              </div>
              <div className="status-list">
                {latestMeshJobs.map((job) => <div key={job.job_id}>
                  <span>{String(job.payload?.source_worker_id)} → {String(job.payload?.target_worker_id)}</span>
                  <b className={job.status === "SUCCEEDED" ? "good" : job.status === "FAILED" ? "error" : ""}>{job.status}</b>
                </div>)}
              </div>
            </div>}
          </section>
          <section className="panel"><h2>Current routing boundary</h2><div className="status-list">
            <div><span>Worker API route</span><b>{networkStatus.controller_routes.join(", ") || "—"}</b></div>
            <div><span>Named worker service route</span><b>{networkStatus.worker_services.join(", ") || "—"}</b></div>
            <div><span>Stream admission cap</span><b>{networkStatus.max_concurrent_open_streams_per_session} concurrent opens per worker session</b></div>
            <div><span>Transport mode</span><b>{networkStatus.routing_mode}</b></div>
            <div><span>Peer service allowlist</span><b>{networkStatus.peer_route_services.join(", ")}</b></div>
            <div><span>Route limits</span><b>{networkStatus.max_concurrent_peer_routes} global · {networkStatus.max_peer_routes_per_source} per source</b></div>
            <div><span>Last completed route duration</span><b>{networkStatus.peer_route_last_duration_seconds.toFixed(3)} seconds</b></div>
          </div><p className="muted">This view reports the persistent Service Desktop Mux relay. It does not claim that the separate GitHub-runner TUN overlay or experimental direct QUIC path is attached to this controller.</p></section>
        </>}
        {page === "machines" && <><div className="page-heading"><div><p className="eyebrow">INFRASTRUCTURE</p><h1>Machines</h1><p className="muted">Live inventory with heartbeat and hardware telemetry. Refreshes every 15 seconds.</p></div><button className="primary" onClick={refresh}>↻ Refresh</button></div>
          {workers.length === 0 ? <section className="empty panel"><div className="empty-icon">▦</div><h2>No workers registered yet</h2><p className="muted">Enroll a worker with the MatrixFlow worker daemon. Online status appears after its first authenticated heartbeat.</p></section> :
            <div className="worker-grid">{workers.map((worker) => <section className="panel worker-card" key={worker.worker_id}><div className="worker-head"><span className="app-icon">▣</span><span className="tag">{worker.state}</span></div><h2>{worker.display_name}</h2><p className="muted">{worker.worker_id}</p><div className="status-list"><div><span>Architecture</span><b>{worker.architecture}</b></div><div><span>Capabilities</span><b>{Object.keys(worker.capabilities).length} reported</b></div><div><span>CPU / RAM available</span><b>{String(worker.telemetry?.cpu_count ?? worker.capabilities.cpu_count ?? "—")} cores / {worker.telemetry?.ram_available_mb ? (Number(worker.telemetry.ram_available_mb) / 1024).toFixed(1) + " GiB free" : "—"}</b></div><div><span>Heartbeat age</span><b>{worker.heartbeat_age_seconds ?? "—"} sec</b></div><div><span>Secure Mux link</span><b>{worker.mux_connected ? "CONNECTED · TLS 1.3" : "Not connected"}</b></div><div><span>Last seen</span><b>{new Date(worker.last_seen_at).toLocaleString()}</b></div></div></section>)}</div>}
        </>}
        {page === "planned-compute" && <><div className="page-heading"><div><p className="eyebrow">DISTRIBUTED EXECUTION</p><h1>Compute Laboratory</h1><p className="muted">Submit bounded jobs to the durable worker queue. Enrolled workers claim tasks independently.</p></div><button className="primary" onClick={refresh}>↻ Refresh</button></div>
          <section className="panel"><h2>Submit a distributed job</h2><div className="status-list"><div><label htmlFor="job-type">Task type</label><select id="job-type" value={jobType} onChange={(e) => setJobType(e.target.value)}><option value="matrixflow.cpu_primes">CPU prime-count benchmark</option><option value="matrixflow.sha256">SHA-256 integrity task</option><option value="matrixflow.fp4_truth_table">FP4 16-function truth table</option><option value="matrixflow.fp4_shard">Native FP4 logic fabric batch</option><option value="matrixflow.resource_verify">Shared resource integrity check</option><option value="system.inventory">Worker hardware inventory</option></select></div>{(jobType === "matrixflow.cpu_primes" || jobType === "matrixflow.sha256" || jobType === "matrixflow.fp4_shard") && <div><label htmlFor="job-input">{jobType === "matrixflow.cpu_primes" ? "Prime search limit (2–2,000,000)" : jobType === "matrixflow.fp4_shard" ? "FP4 shard elements (1–1,048,576)" : "Text to hash (max 1 MiB)"}</label><input id="job-input" value={jobInput} onChange={(e) => setJobInput(e.target.value)} /></div>}{jobType === "matrixflow.fp4_shard" && <div><label htmlFor="fp4-mode">FP4 fabric mode</label><select id="fp4-mode" value={fp4Mode} onChange={(e) => setFp4Mode(e.target.value)}><option value="alu4">Four-bit ALU</option><option value="lut2">All 16 LUT2 functions</option></select><small className="muted">Runs the native C FP4 fabric on worker CPUs and returns deterministic SHA-256 results.</small><label htmlFor="fp4-shards">Parallel shards (1–64)</label><input id="fp4-shards" type="number" min="1" max="64" value={fp4ShardCount} onChange={(e) => setFp4ShardCount(e.target.value)} /></div>}{jobType === "matrixflow.resource_verify" && <div className="resource-pick-list"><label>Shared files to stage on the worker</label>{sharedFiles.length === 0 ? <p className="muted">No shared files available. Upload files in Shared Files first.</p> : sharedFiles.map((file) => <label className="resource-pick" key={file.file_id}><input type="checkbox" checked={selectedResourceIds.includes(file.file_id)} onChange={(event) => setSelectedResourceIds((current) => event.target.checked ? [...current, file.file_id] : current.filter((id) => id !== file.file_id))} /><span>{file.name}<small className="muted"> · {formatBytes(file.size_bytes)} · SHA-256 {file.sha256.slice(0, 12)}…</small></span></label>)}</div>}<div><span>Execution policy</span><b>3 attempts · 120-second lease · allowlisted task only</b></div></div><button className="primary" disabled={jobType === "matrixflow.resource_verify" && selectedResourceIds.length === 0} onClick={submitJob}>Submit job</button></section>
          {Object.entries(fp4Batches).length > 0 && <section className="panel"><div className="panel-heading"><div><h2>FP4 batch progress</h2><p className="muted">Independent shards are claimed by available workers.</p></div></div><div className="status-list">{Object.entries(fp4Batches).map(([batchId, batch]) => <div key={batchId}><span><b>Batch {batchId.slice(0, 8)}</b><small className="muted"> · {batch.total} shards · {batch.running} running</small></span><b>{batch.succeeded}/{batch.total} complete{batch.failed ? " · " + batch.failed + " failed" : ""}</b></div>)}</div></section>}
          <section className="panel"><div className="panel-heading"><div><h2>Distributed job queue</h2><p className="muted">{jobs.length} recent jobs · refreshes every 15 seconds</p></div></div>{jobs.length === 0 ? <p className="muted">No jobs submitted yet.</p> : <div className="status-list">{jobs.map((job) => <div key={job.job_id}><span><b>{job.job_type}</b><small className="muted"> · {job.job_id.slice(0, 8)}{job.payload?.batch_id ? " · batch " + String(job.payload.batch_id).slice(0, 8) + " shard " + (Number(job.payload.shard_index) + 1) + "/" + String(job.payload.shard_count) : ""} · {job.assigned_worker_id ?? "unassigned"}{job.requested_worker_id ? " · requested " + job.requested_worker_id : ""}</small></span><b>{job.status} · {job.attempts}/{job.max_attempts}{job.result ? <small className="muted"> · {JSON.stringify(job.result).slice(0, 100)}</small> : job.error ? <small className="muted"> · {job.error}</small> : null}</b></div>)}</div>}</section>
        </>}
        {page === "planned-ai" && <><div className="page-heading"><div><p className="eyebrow">HYBRID INFERENCE</p><h1>AI Laboratory</h1><p className="muted">Models stay on worker machines. Requests travel over authenticated MatrixFlow Mux streams; raw Ollama ports are never exposed.</p></div><button className="primary" onClick={refresh}>↻ Refresh</button></div><section className="panel"><div className="panel-heading"><div><h2>Available worker models</h2><p className="muted">{models.filter((model) => model.available).length} model endpoint(s) currently reachable over Mux.</p></div></div>{models.length === 0 ? <p className="muted">No Ollama models have been discovered. Install Ollama and load a model on an enrolled worker.</p> : <div className="status-list">{models.map((model) => <div key={model.worker_id + model.model}><span><b>{model.model}</b><small className="muted"> · {model.worker_id} · {(model.size_bytes / (1024 ** 3)).toFixed(1)} GiB</small></span><b>{model.available ? "READY · Mux connected" : model.worker_state + " · " + model.ollama_state}</b></div>)}</div>}</section><section className="panel"><h2>Chat with a worker model</h2><div className="status-list"><div><label htmlFor="ai-model">Model</label><select id="ai-model" value={selectedModel} onChange={(e) => setSelectedModel(e.target.value)}>{models.map((model) => <option key={model.worker_id + model.model} value={model.model}>{model.model} · {model.worker_id}{model.available ? "" : " (unavailable)"}</option>)}</select></div><div><label htmlFor="ai-prompt">Prompt</label><textarea id="ai-prompt" rows={5} value={prompt} onChange={(e) => setPrompt(e.target.value)} placeholder="Ask a model running on one of your workers…" /></div></div><button className="primary" disabled={chatBusy || !selectedModel || !prompt.trim() || !models.some((model) => model.model === selectedModel && model.available)} onClick={submitChat}>{chatBusy ? "Waiting for worker…" : "Send to worker model"}</button>{chatResponse && <div className="chat-response"><p className="eyebrow">MODEL RESPONSE</p><p>{chatResponse}</p></div>}</section></>}
        {page === "planned-services" && <><div className="page-heading"><div><p className="eyebrow">SERVICE OPERATIONS</p><h1>Service Manager</h1><p className="muted">Worker-local service discovery. This view reports health; it does not yet start or stop services.</p></div><button className="primary" onClick={refresh}>↻ Refresh</button></div><section className="panel"><div className="panel-heading"><div><h2>Discovered services</h2><p className="muted">Services are probed locally by each enrolled worker; raw service ports are not exposed.</p></div></div>{services.length === 0 ? <p className="muted">No service telemetry has been reported yet. Enroll a worker daemon to begin local Ollama discovery.</p> : <div className="status-list">{services.map((service) => <div key={service.worker_id + service.service_id}><span><b>{service.service_id === "native_fp4_fabric" ? "MatrixFlow FP4 Fabric" : service.service_id}</b><small className="muted"> · {service.worker_id} · worker {service.worker_state}</small>{service.models.length > 0 && <small className="muted"> · {service.models.map((model) => model.name).join(", ")}</small>}</span><b>{service.state}{service.service_id === "ollama" ? " · " + service.model_count + " model(s)" : ""}</b></div>)}</div>}</section></>}
        {page === "planned-files" && <><div className="page-heading"><div><p className="eyebrow">PERSISTENT RESOURCES</p><h1>Shared Files</h1><p className="muted">Controller-owned storage with authenticated access and SHA-256 integrity metadata.</p></div><button className="secondary" onClick={() => loadFiles().catch((error) => setNotice(error.message))}>↻ Refresh</button></div>
          <section className="panel"><div className="file-storage-heading"><div><h2>Storage capacity</h2><p className="muted">{formatBytes(fileQuota.used_bytes)} used of {formatBytes(fileQuota.quota_bytes)} · {formatBytes(fileQuota.max_file_bytes)} maximum per file</p></div><strong>{fileQuota.quota_bytes ? Math.min(100, (fileQuota.used_bytes / fileQuota.quota_bytes) * 100).toFixed(1) : "0.0"}%</strong></div><div className="storage-track"><div className="storage-fill" style={{ width: Math.min(100, (fileQuota.used_bytes / Math.max(1, fileQuota.quota_bytes)) * 100) + "%" }} /></div></section>
          <section className="panel"><h2>Upload a file</h2><p className="muted">Maximum 64 MiB per file. Files remain on the controller volume; workers do not receive copies automatically.</p><div className="file-upload-row"><input id="shared-file-picker" type="file" onChange={(event) => setSelectedFile(event.target.files?.[0] ?? null)} /><button className="primary" disabled={!selectedFile || fileBusy || (selectedFile?.size ?? 0) > fileQuota.max_file_bytes || fileQuota.used_bytes + (selectedFile?.size ?? 0) > fileQuota.quota_bytes} onClick={uploadSharedFile}>{fileBusy ? "Uploading…" : "Upload file"}</button></div>{selectedFile && <small className="muted">Selected: {selectedFile.name} · {formatBytes(selectedFile.size)}</small>}</section>
          <section className="panel"><div className="panel-heading"><div><h2>Stored files</h2><p className="muted">{sharedFiles.length} file(s) listed · latest 500</p></div></div>{sharedFiles.length === 0 ? <div className="empty"><div className="empty-icon">▧</div><h2>No shared files yet</h2><p className="muted">Upload a file to place it in the controller's persistent shared storage.</p></div> : <div className="shared-file-list">{sharedFiles.map((file) => <div className="shared-file-row" key={file.file_id}><div className="shared-file-main"><span className="app-icon">▤</span><div><strong>{file.name}</strong><small className="muted">{formatBytes(file.size_bytes)} · {new Date(file.created_at).toLocaleString()}</small><small className="file-hash" title={file.sha256}>SHA-256: {file.sha256}</small></div></div><div className="file-actions"><button className="secondary" onClick={() => downloadSharedFile(file)}>Download</button><button className="ghost danger" onClick={() => deleteSharedFile(file)}>Delete</button></div></div>)}</div>}</section>
        </>}
        {page === "planned-monitoring" && <><div className="page-heading"><div><p className="eyebrow">OBSERVABILITY</p><h1>Monitoring</h1><p className="muted">Live inventory from authenticated worker heartbeats.</p></div><button className="primary" onClick={refresh}>↻ Refresh</button></div><div className="metric-grid"><Metric label="Online workers" value={String(summary.online_workers)} detail="Heartbeat age ≤ 90 seconds" /><Metric label="Registered workers" value={String(summary.registered_workers)} detail="Persistent inventory" /><Metric label="CPU cores" value={String(summary.reported_cpu_count)} detail="Reported by online workers" /><Metric label="RAM" value={(summary.reported_ram_total_mb / 1024).toFixed(1) + " GiB"} detail="Total installed RAM reported" /></div><section className="panel"><h2>Worker telemetry</h2><p className="muted">Detailed per-worker measurements are available in Machines. Data refreshes every 15 seconds.</p><button className="secondary" onClick={() => setPage("machines")}>View machine details</button></section></>}
        {selected && page !== "overview" && page !== "machines" && page !== "planned-ai" && page !== "planned-monitoring" && page !== "planned-compute" && page !== "planned-services" && page !== "planned-files" && page !== "planned-network" && <div className="planned panel"><div className="empty-icon">{selected[0]}</div><p className="eyebrow">APPLICATION MODULE</p><h1>{selected[1]}</h1><p className="muted">{selected[3]}</p><p>This application is in the approved build specification. Its operational backend will be delivered in the corresponding implementation stage. This screen does not simulate a running service.</p><button className="secondary" onClick={() => setPage("overview")}>Return to Home</button></div>}
      </main>
    </div>
    <footer className="taskbar"><span>MatrixFlow Service Desktop</span><span>{summary.online_workers}/{summary.registered_workers} worker(s) online · Private control plane</span><span>Stage 2</span></footer>
  </div>;
}

function formatBytes(bytes: number) {
  if (bytes < 1024) return bytes + " B";
  const units = ["KiB", "MiB", "GiB", "TiB"];
  let value = bytes / 1024, index = 0;
  while (value >= 1024 && index < units.length - 1) { value /= 1024; index += 1; }
  return value.toFixed(1) + " " + units[index];
}

function Metric({ label, value, detail }: { label: string; value: string; detail: string }) {
  return <section className="metric-card"><p className="eyebrow">{label}</p><strong>{value}</strong><small>{detail}</small></section>;
}
