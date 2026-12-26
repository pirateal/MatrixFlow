use std::collections::VecDeque;
use std::env;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

const TASKS: usize = 64;
const N: usize = 16;
const STEPS: usize = 12;

#[derive(Clone)]
struct Task { id: usize, seed: u64 }

fn compute(task: &Task) -> (u64, u64) {
    let mut x = task.seed;
    let mut grid = [[0u8; N]; N];
    for row in 0..N {
        for col in 0..N {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            grid[row][col] = (x & 15) as u8;
        }
    }
    let mut activity = 0u64;
    for step in 0..STEPS {
        let mut next = [[0u8; N]; N];
        for y in 0..N {
            for z in 0..N {
                let c = grid[y][z] as u16;
                let n = grid[(y + N - 1) % N][z] as u16;
                let e = grid[y][(z + 1) % N] as u16;
                let s = grid[(y + 1) % N][z] as u16;
                let w = grid[y][(z + N - 1) % N] as u16;
                let v = ((3*c + n*e + (s ^ w) + 2*(n+s+e+w) + ((step as u16)*(c ^ e))) & 15) as u8;
                activity += (v != c as u8) as u64;
                next[y][z] = v;
            }
        }
        grid = next;
    }
    let mut hash = 0xcbf29ce484222325u64;
    let mut sum = 0u64;
    for row in grid.iter() {
        for v in row.iter() {
            sum += *v as u64;
            hash ^= *v as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    let score = activity + sum;
    (score, hash)
}

fn worker(addr: &str, name: &str) -> Result<(), String> {
    let mut stream = TcpStream::connect(addr).map_err(|e| e.to_string())?;
    stream.set_nodelay(true).map_err(|e| e.to_string())?;
    writeln!(stream, "HELLO|{}", name).map_err(|e| e.to_string())?;
    let mut reader = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).map_err(|e| e.to_string())?;
        let parts: Vec<&str> = line.trim().split('|').collect();
        match parts.as_slice() {
            ["TASK", id, seed] => {
                let task = Task { id: id.parse().map_err(|e: std::num::ParseIntError| e.to_string())?,
                                  seed: seed.parse().map_err(|e: std::num::ParseIntError| e.to_string())? };
                let (score, hash) = compute(&task);
                writeln!(stream, "RESULT|{}|{}|{}", task.id, score, hash).map_err(|e| e.to_string())?;
            }
            ["STOP"] => break,
            _ => return Err(format!("unexpected coordinator message: {}", line.trim())),
        }
    }
    println!("worker {} stopped cleanly", name);
    Ok(())
}

fn serve(mut stream: TcpStream, queue: Arc<Mutex<VecDeque<Task>>>,
         completed: Arc<AtomicUsize>, valid: Arc<AtomicUsize>) {
    let peer = stream.peer_addr().map(|p| p.to_string()).unwrap_or_default();
    let reader_stream = match stream.try_clone() { Ok(s) => s, Err(_) => return };
    let mut reader = BufReader::new(reader_stream);
    let mut hello = String::new();
    if reader.read_line(&mut hello).is_err() || !hello.starts_with("HELLO|") { return; }
    let worker_name = hello.trim().strip_prefix("HELLO|").unwrap_or("unknown").to_string();
    println!("REGISTER worker={} peer={}", worker_name, peer);
    loop {
        let task = queue.lock().unwrap().pop_front();
        if let Some(task) = task {
            if writeln!(stream, "TASK|{}|{}", task.id, task.seed).is_err() { break; }
            let mut line = String::new();
            if reader.read_line(&mut line).is_err() { break; }
            let p: Vec<&str> = line.trim().split('|').collect();
            if let ["RESULT", id, score, hash] = p.as_slice() {
                let parsed = (id.parse::<usize>(), score.parse::<u64>(), hash.parse::<u64>());
                if let (Ok(got_id), Ok(got_score), Ok(got_hash)) = parsed {
                    let (expected_score, expected_hash) = compute(&task);
                    if got_id == task.id && got_score == expected_score && got_hash == expected_hash {
                        valid.fetch_add(1, Ordering::SeqCst);
                        println!("RESULT worker={} task={} score={} checksum=verified", worker_name, got_id, got_score);
                    } else {
                        eprintln!("INVALID worker={} task={} expected=({}, {}) got=({}, {})",
                                  worker_name, task.id, expected_score, expected_hash, got_score, got_hash);
                    }
                }
            }
            completed.fetch_add(1, Ordering::SeqCst);
        } else if completed.load(Ordering::SeqCst) >= TASKS {
            let _ = writeln!(stream, "STOP");
            break;
        } else {
            thread::sleep(Duration::from_millis(10));
        }
    }
}

fn coordinator(addr: &str) -> Result<(), String> {
    let listener = TcpListener::bind(addr).map_err(|e| e.to_string())?;
    listener.set_nonblocking(true).map_err(|e| e.to_string())?;
    let queue = Arc::new(Mutex::new((0..TASKS).map(|id| Task {
        id, seed: 0x9e3779b97f4a7c15u64.wrapping_add((id as u64 + 1) * 0x100000001b3)
    }).collect::<VecDeque<_>>()));
    let completed = Arc::new(AtomicUsize::new(0));
    let valid = Arc::new(AtomicUsize::new(0));
    let started = Instant::now();
    let mut handlers = Vec::new();
    println!("COORDINATOR listening={} tasks={} tile={}x{} steps={}", addr, TASKS, N, N, STEPS);
    while completed.load(Ordering::SeqCst) < TASKS {
        match listener.accept() {
            Ok((stream, _)) => {
                let q=queue.clone(); let c=completed.clone(); let v=valid.clone();
                handlers.push(thread::spawn(move || serve(stream, q, c, v)));
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => thread::sleep(Duration::from_millis(20)),
            Err(e) => return Err(e.to_string()),
        }
    }
    for h in handlers { let _ = h.join(); }
    let elapsed = started.elapsed().as_secs_f64();
    let done = completed.load(Ordering::SeqCst);
    let good = valid.load(Ordering::SeqCst);
    println!("SUMMARY tasks={} verified={} failed={} elapsed_seconds={:.6} tasks_per_second={:.3}",
             done, good, done.saturating_sub(good), elapsed, done as f64 / elapsed);
    if done != TASKS || good != TASKS { return Err("task verification incomplete".into()); }
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let result = match args.get(1).map(String::as_str) {
        Some("coordinator") => coordinator(args.get(2).map(String::as_str).unwrap_or("127.0.0.1:47831")),
        Some("worker") => worker(args.get(2).map(String::as_str).unwrap_or("127.0.0.1:47831"),
                                 args.get(3).map(String::as_str).unwrap_or("worker")),
        _ => Err("usage: matrixflow-native-scheduler coordinator [addr] | worker [addr] [name]".into()),
    };
    if let Err(e) = result { eprintln!("ERROR: {}", e); std::process::exit(1); }
}
