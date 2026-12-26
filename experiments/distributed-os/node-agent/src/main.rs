mod memory;

use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, VecDeque},
    env, fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    sync::{Arc, Mutex},
    thread,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TaskSpec { task_id: String, operation: String, a: u8, b: u8, attempts: u8 }
#[derive(Debug, Clone, Serialize, Deserialize)]
struct ShardPlacement { object_id: String, shard_index: usize, node_id: String, bytes: usize, checksum: u64 }
#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Message {
    Register { node_id: String, hostname: String, os: String, arch: String, logical_cpus: usize, total_memory_mb: u64, agent_version: String },
    Heartbeat { node_id: String, available_memory_mb: u64, unix_time: u64 },
    SubmitTask { task: TaskSpec },
    TaskResult { node_id: String, task_id: String, result: u8 },
    SubmitObject { object_id: String, bytes: Vec<u8>, shard_size: usize },
    ShardStored { node_id: String, shard: memory::Shard, #[serde(default)] replica: bool },
    FetchObject { object_id: String },
    GetObject { object_id: String },
    ShardFetched { node_id: String, shard: memory::Shard },
    Ack { accepted: bool, message: String, #[serde(default)] task: Option<TaskSpec>, #[serde(default)] shard: Option<memory::Shard>, #[serde(default)] fetch: Option<(String, usize)>, #[serde(default)] object_bytes: Option<Vec<u8>>, #[serde(default)] replica_shard: Option<memory::Shard> },
}
#[derive(Debug, Clone, Serialize)]
struct NodeInfo {
    node_id: String, hostname: String, os: String, arch: String,
    logical_cpus: usize, total_memory_mb: u64, available_memory_mb: u64,
    agent_version: String, last_seen_unix: u64, online: bool,
}
struct Lease { task: TaskSpec, node_id: String, deadline_unix: u64 }
#[derive(Default)]
struct ClusterState {
    nodes: HashMap<String, NodeInfo>,
    queue: VecDeque<TaskSpec>,
    leases: HashMap<String, Lease>,
    completed: HashMap<String, u8>,
    shard_queue: VecDeque<memory::Shard>,
    shard_leases: HashMap<(String, usize), String>,
    placements: HashMap<(String, usize), ShardPlacement>,
    object_totals: HashMap<String, usize>,
    shard_archive: HashMap<(String, usize), memory::Shard>,
    replica_queue: VecDeque<(memory::Shard,String)>,
    replica_leases: HashMap<(String,usize),String>,
    replicas: HashMap<(String,usize),String>,
    fetch_queue: VecDeque<(String, usize, String)>,
    fetching: HashMap<String, Vec<memory::Shard>>,
    fetched: HashMap<String, Vec<u8>>,
}
type Shared = Arc<Mutex<ClusterState>>;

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
fn compute(task: &TaskSpec) -> Result<u8, String> {
    if task.a > 15 || task.b > 15 { return Err("FP4 operands must be in range 0..15".into()); }
    match task.operation.as_str() {
        "fp4_add" => Ok((task.a + task.b) & 15),
        "fp4_xor" => Ok(task.a ^ task.b),
        "fp4_mul" => Ok((task.a * task.b) & 15),
        _ => Err("unsupported operation; allowed: fp4_add, fp4_xor, fp4_mul".into()),
    }
}
fn send(stream: &mut TcpStream, msg: &Message) -> Result<(), String> {
    let mut bytes = serde_json::to_vec(msg).map_err(|e| e.to_string())?;
    bytes.push(b'\n');
    stream.write_all(&bytes).map_err(|e| e.to_string())
}
fn receive(reader: &mut BufReader<TcpStream>) -> Result<Message, String> {
    let mut line = String::new();
    reader.read_line(&mut line).map_err(|e| e.to_string())?;
    if line.is_empty() { return Err("coordinator closed connection".into()); }
    serde_json::from_str(&line).map_err(|e| format!("invalid coordinator response: {e}"))
}
struct AckPayload { task: Option<TaskSpec>, shard: Option<memory::Shard>, fetch: Option<(String, usize)>, object_bytes: Option<Vec<u8>>, replica_shard: Option<memory::Shard> }
fn read_ack(reader: &mut BufReader<TcpStream>) -> Result<AckPayload, String> {
    match receive(reader)? {
        Message::Ack { accepted: true, message, task, shard, fetch, object_bytes, replica_shard } => { println!("COORDINATOR_ACK {message}"); Ok(AckPayload { task, shard, fetch, object_bytes, replica_shard }) },
        Message::Ack { accepted: false, message, .. } => Err(message),
        _ => Err("unexpected coordinator response".into()),
    }
}
fn status_server(addr: String, state: Shared) {
    let listener = match TcpListener::bind(&addr) { Ok(v) => v, Err(e) => { eprintln!("status endpoint bind {addr}: {e}"); return; } };
    println!("MF_STATUS_LISTENING http://{addr}/status");
    for incoming in listener.incoming() {
        if let Ok(mut stream) = incoming {
            let mut request = [0u8; 1024];
            let n = stream.read(&mut request).unwrap_or(0);
            let first = String::from_utf8_lossy(&request[..n]).lines().next().unwrap_or("").to_string();
            if first.starts_with("GET /status ") || first.starts_with("GET / ") {
                let s = state.lock().unwrap();
                let mut nodes: Vec<NodeInfo> = s.nodes.values().cloned().collect();
                nodes.sort_by(|a,b| a.node_id.cmp(&b.node_id));
                let online = nodes.iter().filter(|n| n.online).count();
                let body = serde_json::json!({"cluster":"MatrixFlow","protocol_version":1,"online_nodes":online,"total_nodes":nodes.len(),"queued_tasks":s.queue.len(),"leased_tasks":s.leases.len(),"completed_tasks":s.completed.len(),"queued_shards":s.shard_queue.len(),"stored_shards":s.placements.len(),"objects":s.object_totals.len(),"shard_placements":s.placements.values().collect::<Vec<_>>(),"fetched_objects":s.fetched.keys().collect::<Vec<_>>(),"replicated_shards":s.replicas.len(),"shard_replicas":s.replicas.iter().map(|(k,v)|serde_json::json!({"object_id":k.0,"shard_index":k.1,"node_id":v})).collect::<Vec<_>>(),"nodes":nodes}).to_string();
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
fn expire_and_requeue(state: Shared) {
    loop {
        thread::sleep(Duration::from_secs(2));
        let cutoff = now().saturating_sub(10);
        let mut s = state.lock().unwrap();
        let mut expired_nodes=Vec::new();
        for node in s.nodes.values_mut() {
            if node.online && node.last_seen_unix < cutoff {
                node.online = false;
                println!("NODE_EXPIRED id={} last_seen={}", node.node_id, node.last_seen_unix);
                expired_nodes.push(node.node_id.clone());
            }
        }
        for node_id in expired_nodes {
            let lost_placements: Vec<(String,usize)> = s.placements.iter()
                .filter(|(_,place)| place.node_id==node_id)
                .map(|(key,_)|key.clone()).collect();
            for key in lost_placements {
                let surviving_replica=s.replicas.get(&key).cloned()
                    .filter(|owner| s.nodes.get(owner).map(|n|n.online).unwrap_or(false));
                if let Some(owner)=surviving_replica {
                    if let Some(place)=s.placements.get_mut(&key) { place.node_id=owner.clone(); }
                    s.replicas.remove(&key);
                    println!("SHARD_PROMOTED object={} index={} replica_node={}",key.0,key.1,owner);
                } else {
                    s.placements.remove(&key);
                    if let Some(shard)=s.shard_archive.get(&key).cloned() {
                        if !s.shard_queue.iter().any(|v| (v.object_id.clone(),v.index)==key)
                            && !s.shard_leases.contains_key(&key) {
                            println!("SHARD_RECOVERY_QUEUED object={} index={} lost_node={}",key.0,key.1,node_id);
                            s.shard_queue.push_back(shard);
                        }
                    }
                }
            }
            let lost_replicas: Vec<(String,usize)> = s.replicas.iter()
                .filter(|(_,owner)| *owner==&node_id)
                .map(|(key,_)|key.clone()).collect();
            for key in lost_replicas {
                s.replicas.remove(&key);
                if let Some(primary)=s.placements.get(&key).map(|p|p.node_id.clone()) {
                    if let Some(shard)=s.shard_archive.get(&key).cloned() {
                        if !s.replica_queue.iter().any(|(v,_)| (v.object_id.clone(),v.index)==key)
                            && !s.replica_leases.contains_key(&key) {
                            println!("SHARD_REPLICA_RECOVERY_QUEUED object={} index={} primary={}",key.0,key.1,primary);
                            s.replica_queue.push_back((shard,primary));
                        }
                    }
                }
            }
            let lost_replica_leases: Vec<(String,usize)> = s.replica_leases.iter()
                .filter(|(_,owner)| *owner==&node_id)
                .map(|(key,_)|key.clone()).collect();
            for key in lost_replica_leases {
                s.replica_leases.remove(&key);
                if let Some(primary)=s.placements.get(&key).map(|p|p.node_id.clone()) {
                    if let Some(shard)=s.shard_archive.get(&key).cloned() {
                        s.replica_queue.push_back((shard,primary));
                    }
                }
            }
            let pending: Vec<(String,usize)> = s.shard_leases.iter()
                .filter(|(_,owner)| *owner==&node_id)
                .map(|(key,_)|key.clone()).collect();
            for key in pending {
                s.shard_leases.remove(&key);
                if let Some(shard)=s.shard_archive.get(&key).cloned() {
                    if !s.shard_queue.iter().any(|v| (v.object_id.clone(),v.index)==key) {
                        println!("SHARD_RECOVERY_QUEUED object={} index={} lost_lease_node={}",key.0,key.1,node_id);
                        s.shard_queue.push_back(shard);
                    }
                }
            }
        }
        let expired: Vec<String> = s.leases.iter().filter(|(_, lease)| lease.deadline_unix <= now()).map(|(id,_)| id.clone()).collect();
        for id in expired {
            if let Some(mut lease) = s.leases.remove(&id) {
                lease.task.attempts += 1;
                if lease.task.attempts < 3 {
                    println!("TASK_REQUEUED id={} attempt={}", id, lease.task.attempts);
                    s.queue.push_back(lease.task);
                } else { println!("TASK_FAILED id={} reason=lease_expired", id); }
            }
        }
    }
}
fn serve(addr: &str, status_addr: &str) -> Result<(), String> {
    let state: Shared = Arc::new(Mutex::new(ClusterState::default()));
    let status_state = Arc::clone(&state);
    let status_bind = status_addr.to_string();
    thread::spawn(move || status_server(status_bind, status_state));
    let expiry_state = Arc::clone(&state);
    thread::spawn(move || expire_and_requeue(expiry_state));
    let listener = TcpListener::bind(addr).map_err(|e| format!("bind {addr}: {e}"))?;
    println!("MF_COORDINATOR_LISTENING {addr}");
    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => { let shared = Arc::clone(&state); thread::spawn(move || handle_client(stream, shared)); }
            Err(e) => eprintln!("accept error: {e}"),
        }
    }
    Ok(())
}
fn handle_client(mut stream: TcpStream, state: Shared) {
    let peer = stream.peer_addr().map(|x| x.to_string()).unwrap_or_default();
    let reader_stream = match stream.try_clone() { Ok(s) => s, Err(e) => { eprintln!("clone {peer}: {e}"); return; } };
    let mut reader = BufReader::new(reader_stream);
    loop {
        let mut line = String::new();
        match reader.read_line(&mut line) { Ok(0) => break, Ok(_) => {}, Err(e) => { eprintln!("read {peer}: {e}"); break; } }
        let response = match serde_json::from_str::<Message>(&line) {
            Ok(Message::Register { node_id, hostname, os, arch, logical_cpus, total_memory_mb, agent_version }) => {
                if node_id.trim().is_empty() || node_id.len() > 128 {
                    Message::Ack { accepted: false, message: "node_id must contain 1-128 characters".into(), task: None, shard: None, fetch: None, object_bytes: None, replica_shard: None }
                } else {
                    let info = NodeInfo { node_id: node_id.clone(), hostname: hostname.clone(), os: os.clone(), arch: arch.clone(), logical_cpus, total_memory_mb, available_memory_mb: 0, agent_version, last_seen_unix: now(), online: true };
                    state.lock().unwrap().nodes.insert(node_id.clone(), info);
                    println!("NODE_REGISTERED id={node_id} host={hostname} os={os} arch={arch} cpus={logical_cpus} ram_mb={total_memory_mb} peer={peer}");
                    Message::Ack { accepted: true, message: format!("registered {node_id}"), task: None, shard: None, fetch: None, object_bytes: None, replica_shard: None }
                }
            },
            Ok(Message::Heartbeat { node_id, available_memory_mb, unix_time: _ }) => {
                let mut s = state.lock().unwrap();
                if let Some(node) = s.nodes.get_mut(&node_id) {
                    node.available_memory_mb = available_memory_mb;
                    node.last_seen_unix = now();
                    node.online = true;
                    let task = s.queue.pop_front();
                    let shard_to_send = s.shard_queue.pop_front();
                    let replica_to_send = s.replica_queue.iter().position(|(shard,_)| { let key=(shard.object_id.clone(),shard.index); s.placements.get(&key).map(|place| place.node_id != node_id).unwrap_or(false) && !s.replicas.contains_key(&key) && !s.replica_leases.contains_key(&key) }).and_then(|i| s.replica_queue.remove(i)).map(|(shard,_)| shard);
                    if let Some(shard)=&replica_to_send { s.replica_leases.insert((shard.object_id.clone(),shard.index),node_id.clone()); println!("SHARD_REPLICA_ASSIGNED object={} index={} node={node_id}",shard.object_id,shard.index); }
                    let fetch_to_send = s.fetch_queue.iter().position(|(_,_,owner)| owner == &node_id).and_then(|i| s.fetch_queue.remove(i)).map(|(object,index,_)|(object,index));
                    if let Some(shard) = &shard_to_send { s.shard_leases.insert((shard.object_id.clone(), shard.index), node_id.clone()); println!("SHARD_ASSIGNED object={} index={} node={node_id}", shard.object_id, shard.index); }
                    if let Some(t) = &task {
                        println!("TASK_ASSIGNED id={} node={node_id}", t.task_id);
                        s.leases.insert(t.task_id.clone(), Lease { task: t.clone(), node_id: node_id.clone(), deadline_unix: now() + 15 });
                    }
                    println!("NODE_HEARTBEAT id={node_id} available_ram_mb={available_memory_mb}");
                    Message::Ack { accepted: true, message: "heartbeat accepted".into(), task, shard: shard_to_send, fetch: fetch_to_send, object_bytes: None, replica_shard: replica_to_send }
                } else { Message::Ack { accepted: false, message: "node must register before heartbeat".into(), task: None, shard: None, fetch: None, object_bytes: None, replica_shard: None } }
            },
            Ok(Message::SubmitTask { task }) => {
                let mut s = state.lock().unwrap();
                if task.task_id.trim().is_empty() || task.task_id.len() > 128 {
                    Message::Ack { accepted: false, message: "task_id must contain 1-128 characters".into(), task: None, shard: None, fetch: None, object_bytes: None, replica_shard: None }
                } else if compute(&task).is_err() {
                    Message::Ack { accepted: false, message: compute(&task).unwrap_err(), task: None, shard: None, fetch: None, object_bytes: None, replica_shard: None }
                } else if s.completed.contains_key(&task.task_id) || s.leases.contains_key(&task.task_id) || s.queue.iter().any(|t| t.task_id == task.task_id) {
                    Message::Ack { accepted: false, message: "duplicate task_id".into(), task: None, shard: None, fetch: None, object_bytes: None, replica_shard: None }
                } else {
                    println!("TASK_QUEUED id={} op={} a={} b={}", task.task_id, task.operation, task.a, task.b);
                    s.queue.push_back(task);
                    Message::Ack { accepted: true, message: "task queued".into(), task: None, shard: None, fetch: None, object_bytes: None, replica_shard: None }
                }
            },
            Ok(Message::SubmitObject { object_id, bytes, shard_size }) => {
                if object_id.trim().is_empty() || object_id.len() > 128 || shard_size == 0 || shard_size > 1024 * 1024 || bytes.len() > 16 * 1024 * 1024 {
                    Message::Ack { accepted: false, message: "object_id, shard_size or object size outside allowed limits".into(), task: None, shard: None, fetch: None, object_bytes: None, replica_shard: None }
                } else {
                    match memory::shard_object(&object_id, &bytes, shard_size) {
                        Ok(shards) => { let mut s = state.lock().unwrap(); if s.object_totals.contains_key(&object_id) { Message::Ack { accepted: false, message: "object_id already exists".into(), task: None, shard: None, fetch: None, object_bytes: None, replica_shard: None } } else { let count=shards.len(); s.object_totals.insert(object_id.clone(), count); for shard in shards { s.shard_archive.insert((shard.object_id.clone(),shard.index),shard.clone()); s.shard_queue.push_back(shard); } println!("OBJECT_QUEUED id={object_id} bytes={} shards={count}", bytes.len()); Message::Ack { accepted: true, message: format!("object queued with {count} shards"), task: None, shard: None, fetch: None, object_bytes: None, replica_shard: None } } },
                        Err(e) => Message::Ack { accepted: false, message: e, task: None, shard: None, fetch: None, object_bytes: None, replica_shard: None }
                    }
                }
            },
            Ok(Message::FetchObject { object_id }) => {
                let mut s=state.lock().unwrap();
                if let Some(total)=s.object_totals.get(&object_id).copied() {
                    s.fetched.remove(&object_id);
                    s.fetching.insert(object_id.clone(), Vec::new());
                    for index in 0..total {
                        if let Some(owner)=s.placements.get(&(object_id.clone(),index)).map(|place| place.node_id.clone()) {
                            s.fetch_queue.push_back((object_id.clone(),index,owner));
                        }
                    }
                    Message::Ack { accepted:true, message:format!("fetch queued for {total} shards"), task:None, shard:None, fetch:None, object_bytes:None, replica_shard:None }
                } else { Message::Ack { accepted:false, message:"unknown object".into(), task:None, shard:None, fetch:None, object_bytes:None, replica_shard:None } }
            },
            Ok(Message::GetObject { object_id }) => {
                let s=state.lock().unwrap();
                match s.fetched.get(&object_id) {
                    Some(bytes)=>Message::Ack { accepted:true, message:"object reconstructed".into(), task:None, shard:None, fetch:None, object_bytes:Some(bytes.clone()), replica_shard:None },
                    None=>Message::Ack { accepted:false, message:"object not yet reconstructed".into(), task:None, shard:None, fetch:None, object_bytes:None, replica_shard:None }
                }
            },
            Ok(Message::ShardFetched { node_id, shard }) => {
                let mut s=state.lock().unwrap();
                let key=(shard.object_id.clone(),shard.index);
                let valid=s.placements.get(&key).map(|p|p.node_id==node_id && p.checksum==shard.checksum).unwrap_or(false)
                    && memory::checksum(&shard.bytes)==shard.checksum;
                if valid {
                    let collected={ let parts=s.fetching.entry(shard.object_id.clone()).or_default();
                        if !parts.iter().any(|v|v.index==shard.index) { parts.push(shard.clone()); }
                        parts.len()
                    };
                    let total=s.object_totals.get(&shard.object_id).copied().unwrap_or(0);
                    if collected==total {
                        if let Some(parts)=s.fetching.remove(&shard.object_id) {
                            match memory::reassemble(&parts) {
                                Ok(bytes)=>{ println!("OBJECT_RECONSTRUCTED id={} bytes={} shards={}",shard.object_id,bytes.len(),total); s.fetched.insert(shard.object_id.clone(),bytes); },
                                Err(e)=>println!("OBJECT_RECONSTRUCTION_FAILED id={} error={e}",shard.object_id)
                            }
                        }
                    }
                    Message::Ack { accepted:true, message:"fetched shard verified".into(), task:None, shard:None, fetch:None, object_bytes:None, replica_shard:None }
                } else { Message::Ack { accepted:false, message:"fetched shard ownership or checksum validation failed".into(), task:None, shard:None, fetch:None, object_bytes:None, replica_shard:None } }
            },
            Ok(Message::ShardStored { node_id, shard, replica }) => {
                let mut s = state.lock().unwrap();
                let key=(shard.object_id.clone(),shard.index);
                let checksum_ok=memory::checksum(&shard.bytes)==shard.checksum;
                if replica {
                    let valid=s.replica_leases.get(&key).map(|owner|owner==&node_id).unwrap_or(false) && checksum_ok
                        && s.placements.get(&key).map(|p|p.node_id!=node_id).unwrap_or(false);
                    if valid {
                        s.replica_leases.remove(&key);
                        s.replicas.insert(key,node_id.clone());
                        println!("SHARD_REPLICATED object={} index={} node={}",shard.object_id,shard.index,node_id);
                        Message::Ack { accepted:true, message:"replica placement verified".into(), task:None, shard:None, fetch:None, object_bytes:None, replica_shard:None }
                    } else { Message::Ack { accepted:false, message:"replica lease or checksum validation failed".into(), task:None, shard:None, fetch:None, object_bytes:None, replica_shard:None } }
                } else {
                    let valid=s.shard_leases.get(&key).map(|owner|owner==&node_id).unwrap_or(false) && checksum_ok;
                    if valid {
                        s.shard_leases.remove(&key);
                        let entry=ShardPlacement { object_id:shard.object_id.clone(), shard_index:shard.index, node_id:node_id.clone(), bytes:shard.bytes.len(), checksum:shard.checksum };
                        s.placements.insert(key.clone(),entry);
                        let online=s.nodes.values().filter(|n|n.online).count();
                        if online>1 && !s.replicas.contains_key(&key) && !s.replica_leases.contains_key(&key) {
                            s.replica_queue.push_back((shard.clone(),node_id.clone()));
                        }
                        println!("SHARD_STORED object={} index={} node={} bytes={}",shard.object_id,shard.index,node_id,shard.bytes.len());
                        Message::Ack { accepted:true, message:"shard placement verified".into(), task:None, shard:None, fetch:None, object_bytes:None, replica_shard:None }
                    } else { Message::Ack { accepted:false, message:"shard lease or checksum validation failed".into(), task:None, shard:None, fetch:None, object_bytes:None, replica_shard:None } }
                }
            },
            Ok(Message::TaskResult { node_id, task_id, result }) => {
                let mut s = state.lock().unwrap();
                match s.leases.remove(&task_id) {
                    Some(lease) if lease.node_id == node_id => {
                        match compute(&lease.task) {
                            Ok(expected) if expected == result => {
                                s.completed.insert(task_id.clone(), result);
                                println!("TASK_VERIFIED id={task_id} node={node_id} result={result}");
                                Message::Ack { accepted: true, message: "result independently verified".into(), task: None, shard: None, fetch: None, object_bytes: None, replica_shard: None }
                            },
                            Ok(expected) => {
                                println!("TASK_REJECTED id={task_id} expected={expected} got={result}");
                                Message::Ack { accepted: false, message: "result verification failed".into(), task: None, shard: None, fetch: None, object_bytes: None, replica_shard: None }
                            },
                            Err(e) => Message::Ack { accepted: false, message: e, task: None, shard: None, fetch: None, object_bytes: None, replica_shard: None },
                        }
                    },
                    Some(lease) => {
                        s.leases.insert(task_id, lease);
                        Message::Ack { accepted: false, message: "task lease belongs to another node".into(), task: None, shard: None, fetch: None, object_bytes: None, replica_shard: None }
                    },
                    None => Message::Ack { accepted: false, message: "unknown or expired task lease".into(), task: None, shard: None, fetch: None, object_bytes: None, replica_shard: None },
                }
            },
            Ok(_) => Message::Ack { accepted: false, message: "unsupported message for this endpoint".into(), task: None, shard: None, fetch: None, object_bytes: None, replica_shard: None },
            Err(e) => Message::Ack { accepted: false, message: format!("invalid message: {e}"), task: None, shard: None, fetch: None, object_bytes: None, replica_shard: None },
        };
        if send(&mut stream, &response).is_err() { break; }
    }
    println!("CLIENT_DISCONNECTED peer={peer}");
}
fn agent(addr: &str, node_id: &str) -> Result<(), String> {
    let mut shard_cache = memory::ShardCache::new(64 * 1024 * 1024);
    loop {
        match TcpStream::connect(addr) {
            Ok(mut stream) => {
                let _ = stream.set_nodelay(true);
                let reader_stream = stream.try_clone().map_err(|e| e.to_string())?;
                let mut reader = BufReader::new(reader_stream);
                let (total, _) = memory_mb();
                let registration = Message::Register {
                    node_id: node_id.into(), hostname: hostname(), os: env::consts::OS.into(), arch: env::consts::ARCH.into(),
                    logical_cpus: thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
                    total_memory_mb: total, agent_version: env!("CARGO_PKG_VERSION").into(),
                };
                if let Err(e) = send(&mut stream, &registration).and_then(|_| read_ack(&mut reader).map(|_| ())) {
                    eprintln!("registration failed: {e}"); thread::sleep(Duration::from_secs(2)); continue;
                }
                println!("AGENT_CONNECTED id={node_id} coordinator={addr}");
                loop {
                    thread::sleep(Duration::from_secs(3));
                    let (_, available) = memory_mb();
                    let beat = Message::Heartbeat { node_id: node_id.into(), available_memory_mb: available, unix_time: now() };
                    if let Err(e) = send(&mut stream, &beat) { eprintln!("heartbeat send failed: {e}"); break; }
                    match read_ack(&mut reader) {
                        Ok(payload) => {
                            if let Some(shard) = payload.shard {
                                let report_shard = shard.clone();
                                match shard_cache.insert(shard) {
                                    Ok(()) => {
                                        println!("SHARD_CACHED object={} index={} bytes={}", report_shard.object_id, report_shard.index, report_shard.bytes.len());
                                        let report = Message::ShardStored { node_id: node_id.into(), shard: report_shard, replica: false };
                                        if let Err(e) = send(&mut stream, &report).and_then(|_| read_ack(&mut reader).map(|_| ())) { eprintln!("shard store report failed: {e}"); break; }
                                    },
                                    Err(e) => eprintln!("SHARD_STORE_REJECTED {e}"),
                                }
                            }
                            if let Some(shard) = payload.replica_shard {
                                let report_shard=shard.clone();
                                match shard_cache.insert(shard) {
                                    Ok(()) => {
                                        let report=Message::ShardStored { node_id:node_id.into(), shard:report_shard, replica:true };
                                        if let Err(e)=send(&mut stream,&report).and_then(|_|read_ack(&mut reader).map(|_|())) {
                                            eprintln!("replica store report failed: {e}"); break;
                                        }
                                    },
                                    Err(e)=>eprintln!("SHARD_REPLICA_REJECTED {e}"),
                                }
                            }
                            if let Some((object_id,index)) = payload.fetch {
                                if let Some(shard) = shard_cache.get(&object_id,index).cloned() {
                                    let report=Message::ShardFetched { node_id:node_id.into(), shard };
                                    if let Err(e)=send(&mut stream,&report).and_then(|_|read_ack(&mut reader).map(|_|())) {
                                        eprintln!("fetch shard report failed: {e}"); break;
                                    }
                                } else { eprintln!("SHARD_FETCH_MISS object={object_id} index={index}"); }
                            }
                            if let Some(task) = payload.task {
                                let result = match compute(&task) { Ok(v) => v, Err(e) => { eprintln!("task {} rejected locally: {e}", task.task_id); continue; } };
                                println!("TASK_EXECUTED id={} result={result}", task.task_id);
                                let report = Message::TaskResult { node_id: node_id.into(), task_id: task.task_id, result };
                                if let Err(e) = send(&mut stream, &report).and_then(|_| read_ack(&mut reader).map(|_| ())) { eprintln!("task result report failed: {e}"); break; }
                            }
                        },
                        Err(e) => { eprintln!("connection lost: {e}"); break; }
                    }
                }
            },
            Err(e) => eprintln!("connect {addr} failed: {e}"),
        }
        println!("AGENT_RECONNECTING id={node_id}");
        thread::sleep(Duration::from_secs(2));
    }
}
fn submit(addr: &str, task_id: &str, operation: &str, a: u8, b: u8) -> Result<(), String> {
    let task = TaskSpec { task_id: task_id.into(), operation: operation.into(), a, b, attempts: 0 };
    compute(&task)?;
    let mut stream = TcpStream::connect(addr).map_err(|e| e.to_string())?;
    let reader_stream = stream.try_clone().map_err(|e| e.to_string())?;
    let mut reader = BufReader::new(reader_stream);
    send(&mut stream, &Message::SubmitTask { task })?;
    read_ack(&mut reader).map(|_| ())
}
fn fetch_object(addr: &str, object_id: &str) -> Result<Vec<u8>, String> {
    let mut stream=TcpStream::connect(addr).map_err(|e|e.to_string())?;
    let reader_stream=stream.try_clone().map_err(|e|e.to_string())?;
    let mut reader=BufReader::new(reader_stream);
    send(&mut stream,&Message::FetchObject { object_id:object_id.into() })?;
    read_ack(&mut reader)?;
    for _ in 0..60 {
        thread::sleep(Duration::from_secs(1));
        send(&mut stream,&Message::GetObject { object_id:object_id.into() })?;
        match read_ack(&mut reader) {
            Ok(a)=>if let Some(bytes)=a.object_bytes { return Ok(bytes); },
            Err(e) if e.contains("not yet reconstructed")=>{},
            Err(e)=>return Err(e)
        }
    }
    Err("timed out waiting for object reconstruction".into())
}
fn store_object(addr: &str, object_id: &str, bytes: &[u8], shard_size: usize) -> Result<(), String> {
    let mut stream=TcpStream::connect(addr).map_err(|e|e.to_string())?; let reader_stream=stream.try_clone().map_err(|e|e.to_string())?; let mut reader=BufReader::new(reader_stream);
    send(&mut stream,&Message::SubmitObject { object_id:object_id.into(), bytes:bytes.to_vec(), shard_size })?; read_ack(&mut reader).map(|_|())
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
        Some("fetch") => {
            let addr=args.get(2).map(String::as_str).unwrap_or("127.0.0.1:47831");
            let id=args.get(3).map(String::as_str).unwrap_or("object-1");
            match fetch_object(addr,id) {
                Ok(bytes)=>{ println!("OBJECT_FETCHED id={id} bytes={} hex={}",bytes.len(),bytes.iter().map(|b|format!("{b:02x}")).collect::<String>()); Ok(()) },
                Err(e)=>Err(e)
            }
        },
        Some("store") => {
            let addr=args.get(2).map(String::as_str).unwrap_or("127.0.0.1:47831");
            let id=args.get(3).map(String::as_str).unwrap_or("object-1");
            let data=args.get(4).map(String::as_bytes).unwrap_or(b"");
            let shard_size=args.get(5).and_then(|v|v.parse().ok()).unwrap_or(1024);
            store_object(addr,id,data,shard_size)
        },
        Some("submit") => {
            let addr = args.get(2).map(String::as_str).unwrap_or("127.0.0.1:47831");
            let id = args.get(3).map(String::as_str).unwrap_or("task-1");
            let op = args.get(4).map(String::as_str).unwrap_or("fp4_add");
            let a = args.get(5).and_then(|v| v.parse().ok()).unwrap_or(0);
            let b = args.get(6).and_then(|v| v.parse().ok()).unwrap_or(0);
            submit(addr, id, op, a, b)
        },
        _ => Err("usage: mf-node coordinator [bind-address] [status-bind-address] | agent [coordinator-address] [node-id] | submit [coordinator-address] [task-id] [fp4_add|fp4_xor] [a] [b] | store [coordinator-address] [object-id] [text] [shard-size] | fetch [coordinator-address] [object-id]".into()),
    };
    if let Err(e) = result { eprintln!("FATAL: {e}"); std::process::exit(1); }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp4_add_wraps_modulo_sixteen() {
        let t = TaskSpec { task_id: "t".into(), operation: "fp4_add".into(), a: 15, b: 3, attempts: 0 };
        assert_eq!(compute(&t).unwrap(), 2);
    }

    #[test]
    fn fp4_xor_matches_bitwise_result() {
        let t = TaskSpec { task_id: "t".into(), operation: "fp4_xor".into(), a: 13, b: 6, attempts: 0 };
        assert_eq!(compute(&t).unwrap(), 11);
    }

    #[test]
    fn fp4_mul_wraps_modulo_sixteen() {
        let t = TaskSpec { task_id: "t".into(), operation: "fp4_mul".into(), a: 7, b: 9, attempts: 0 };
        assert_eq!(compute(&t).unwrap(), 15);
    }

    #[test]
    fn fp4_rejects_out_of_range_operands() {
        let t = TaskSpec { task_id: "t".into(), operation: "fp4_add".into(), a: 16, b: 0, attempts: 0 };
        assert!(compute(&t).is_err());
    }

    #[test]
    fn unknown_operations_are_rejected() {
        let t = TaskSpec { task_id: "t".into(), operation: "shell".into(), a: 1, b: 2, attempts: 0 };
        assert!(compute(&t).is_err());
    }
}
