use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    env, fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    sync::{Arc, Mutex},
    thread,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Message {
    Register { node_id: String, hostname: String, os: String, arch: String, logical_cpus: usize, total_memory_mb: u64, agent_version: String },
    Heartbeat { node_id: String, available_memory_mb: u64, unix_time: u64 },
    Ack { accepted: bool, message: String },
}

#[derive(Debug, Clone, Serialize)]
struct NodeInfo {
    node_id: String,
    hostname: String,
    os: String,
    arch: String,
    logical_cpus: usize,
    total_memory_mb: u64,
    available_memory_mb: u64,
    agent_version: String,
    last_seen_unix: u64,
    online: bool,
}
type Registry = Arc<Mutex<HashMap<String, NodeInfo>>>;

fn now() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() }
fn hostname() -> String { env::var("HOSTNAME").or_else(|_| env::var("COMPUTERNAME")).unwrap_or_else(|_| "unknown-host".into()) }
fn memory_mb() -> (u64, u64) {
    if let Ok(s) = fs::read_to_string("/proc/meminfo") {
        let mut total = 0; let mut available = 0;
        for line in s.lines() {
            if let Some(v) = line.strip_prefix("MemTotal:") { total = v.split_whitespace().next().and_then(|x| x.parse::<u64>().ok()).unwrap_or(0) / 1024; }
            if let Some(v) = line.strip_prefix("MemAvailable:") { available = v.split_whitespace().next().and_then(|x| x.parse::<u64>().ok()).unwrap_or(0) / 1024; }
        }
        return (total, available);
    }
    (0, 0)
}
fn send(stream: &mut TcpStream, msg: &Message) -> Result<(), String> {
    let mut bytes = serde_json::to_vec(msg).map_err(|e| e.to_string())?;
    bytes.push(b'\n');
    stream.write_all(&bytes).map_err(|e| e.to_string())
}
fn read_ack(reader: &mut BufReader<TcpStream>) -> Result<(), String> {
    let mut line = String::new();
    reader.read_line(&mut line).map_err(|e| e.to_string())?;
    let msg: Message = serde_json::from_str(&line).map_err(|e| format!("invalid coordinator response: {e}"))?;
    match msg { Message::Ack { accepted: true, message } => { println!("COORDINATOR_ACK {message}"); Ok(()) }, Message::Ack { accepted: false, message } => Err(message), _ => Err("unexpected coordinator response".into()) }
}
fn status_server(addr: String, registry: Registry) {
    let listener = match TcpListener::bind(&addr) { Ok(v) => v, Err(e) => { eprintln!("status endpoint bind {addr}: {e}"); return; } };
    println!("MF_STATUS_LISTENING http://{addr}/status");
    for incoming in listener.incoming() {
        if let Ok(mut stream) = incoming {
            let mut request = [0u8; 1024];
            let n = stream.read(&mut request).unwrap_or(0);
            let first = String::from_utf8_lossy(&request[..n]).lines().next().unwrap_or("").to_string();
            if first.starts_with("GET /status ") || first.starts_with("GET / ") {
                let mut nodes: Vec<NodeInfo> = registry.lock().unwrap().values().cloned().collect();
                nodes.sort_by(|a,b| a.node_id.cmp(&b.node_id));
                let online = nodes.iter().filter(|n| n.online).count();
                let body = serde_json::json!({"cluster":"MatrixFlow","protocol_version":1,"online_nodes":online,"total_nodes":nodes.len(),"nodes":nodes}).to_string();
                let response = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body);
                let _ = stream.write_all(response.as_bytes());
            } else {
                let body = "use GET /status\n";
                let response = format!("HTTP/1.1 404 Not Found\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body);
                let _ = stream.write_all(response.as_bytes());
            }
        }
    }
}
fn expire_nodes(registry: Registry) {
    loop {
        thread::sleep(Duration::from_secs(2));
        let cutoff = now().saturating_sub(10);
        if let Ok(mut nodes) = registry.lock() {
            for node in nodes.values_mut() {
                if node.online && node.last_seen_unix < cutoff {
                    node.online = false;
                    println!("NODE_EXPIRED id={} last_seen={}", node.node_id, node.last_seen_unix);
                }
            }
        }
    }
}
fn serve(addr: &str, status_addr: &str) -> Result<(), String> {
    let registry: Registry = Arc::new(Mutex::new(HashMap::new()));
    let status_registry = Arc::clone(&registry);
    let status_bind = status_addr.to_string();
    thread::spawn(move || status_server(status_bind, status_registry));
    let expiry_registry = Arc::clone(&registry);
    thread::spawn(move || expire_nodes(expiry_registry));
    let listener = TcpListener::bind(addr).map_err(|e| format!("bind {addr}: {e}"))?;
    println!("MF_COORDINATOR_LISTENING {addr}");
    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => { let shared = Arc::clone(&registry); thread::spawn(move || handle_node(stream, shared)); }
            Err(e) => eprintln!("accept error: {e}"),
        }
    }
    Ok(())
}
fn handle_node(mut stream: TcpStream, registry: Registry) {
    let peer = stream.peer_addr().map(|x| x.to_string()).unwrap_or_default();
    let reader_stream = match stream.try_clone() { Ok(s) => s, Err(e) => { eprintln!("clone {peer}: {e}"); return; } };
    let mut reader = BufReader::new(reader_stream);
    loop {
        let mut line = String::new();
        match reader.read_line(&mut line) { Ok(0) => break, Ok(_) => {}, Err(e) => { eprintln!("read {peer}: {e}"); break; } }
        let parsed = serde_json::from_str::<Message>(&line);
        let response = match parsed {
            Ok(Message::Register { node_id, hostname, os, arch, logical_cpus, total_memory_mb, agent_version }) => {
                if node_id.trim().is_empty() || node_id.len() > 128 {
                    Message::Ack { accepted: false, message: "node_id must contain 1-128 characters".into() }
                } else {
                    let info = NodeInfo { node_id: node_id.clone(), hostname: hostname.clone(), os: os.clone(), arch: arch.clone(), logical_cpus, total_memory_mb, available_memory_mb: 0, agent_version: agent_version.clone(), last_seen_unix: now(), online: true };
                    registry.lock().unwrap().insert(node_id.clone(), info);
                    println!("NODE_REGISTERED id={node_id} host={hostname} os={os} arch={arch} cpus={logical_cpus} ram_mb={total_memory_mb} agent={agent_version} peer={peer}");
                    Message::Ack { accepted: true, message: format!("registered {node_id}") }
                }
            },
            Ok(Message::Heartbeat { node_id, available_memory_mb, unix_time: _ }) => {
                let mut nodes = registry.lock().unwrap();
                match nodes.get_mut(&node_id) {
                    Some(node) => {
                        node.available_memory_mb = available_memory_mb;
                        node.last_seen_unix = now();
                        node.online = true;
                        println!("NODE_HEARTBEAT id={node_id} available_ram_mb={available_memory_mb}");
                        Message::Ack { accepted: true, message: "heartbeat accepted".into() }
                    },
                    None => Message::Ack { accepted: false, message: "node must register before heartbeat".into() },
                }
            },
            Ok(_) => Message::Ack { accepted: false, message: "client may only register or heartbeat".into() },
            Err(e) => Message::Ack { accepted: false, message: format!("invalid message: {e}") },
        };
        if send(&mut stream, &response).is_err() { break; }
    }
    println!("NODE_DISCONNECTED peer={peer}");
}
fn agent(addr: &str, node_id: &str) -> Result<(), String> {
    loop {
        match TcpStream::connect(addr) {
            Ok(mut stream) => {
                let _ = stream.set_nodelay(true);
                let reader_stream = stream.try_clone().map_err(|e| e.to_string())?;
                let mut reader = BufReader::new(reader_stream);
                let (total, _) = memory_mb();
                let registration = Message::Register {
                    node_id: node_id.into(), hostname: hostname(),
                    os: env::consts::OS.into(), arch: env::consts::ARCH.into(),
                    logical_cpus: thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
                    total_memory_mb: total, agent_version: env!("CARGO_PKG_VERSION").into(),
                };
                if let Err(e) = send(&mut stream, &registration).and_then(|_| read_ack(&mut reader)) {
                    eprintln!("registration failed: {e}"); thread::sleep(Duration::from_secs(2)); continue;
                }
                println!("AGENT_CONNECTED id={node_id} coordinator={addr}");
                loop {
                    thread::sleep(Duration::from_secs(3));
                    let (_, available) = memory_mb();
                    let beat = Message::Heartbeat { node_id: node_id.into(), available_memory_mb: available, unix_time: now() };
                    if let Err(e) = send(&mut stream, &beat).and_then(|_| read_ack(&mut reader)) {
                        eprintln!("connection lost: {e}"); break;
                    }
                }
            },
            Err(e) => eprintln!("connect {addr} failed: {e}"),
        }
        println!("AGENT_RECONNECTING id={node_id}");
        thread::sleep(Duration::from_secs(2));
    }
}
fn main() {
    let args: Vec<String> = env::args().collect();
    let result = match args.get(1).map(String::as_str) {
        Some("coordinator") => serve(args.get(2).map(String::as_str).unwrap_or("0.0.0.0:47831"), args.get(3).map(String::as_str).unwrap_or("0.0.0.0:47832")),
        Some("agent") => {
            let addr = args.get(2).map(String::as_str).unwrap_or("127.0.0.1:47831");
            let id = args.get(3).map(String::as_str).unwrap_or("node-unnamed");
            agent(addr, id)
        },
        _ => Err("usage: mf-node coordinator [bind-address] [status-bind-address] | mf-node agent [coordinator-address] [node-id]".into()),
    };
    if let Err(e) = result { eprintln!("FATAL: {e}"); std::process::exit(1); }
}
