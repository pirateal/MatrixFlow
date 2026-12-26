use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Shard {
    pub object_id: String,
    pub index: usize,
    pub total_shards: usize,
    pub offset: usize,
    pub bytes: Vec<u8>,
    pub checksum: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredShard {
    pub shard: Shard,
}

pub fn checksum(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for byte in bytes {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

pub fn shard_object(object_id: &str, bytes: &[u8], shard_size: usize) -> Result<Vec<Shard>, String> {
    if object_id.is_empty() { return Err("object_id cannot be empty".into()); }
    if shard_size == 0 { return Err("shard_size must be greater than zero".into()); }
    let total = bytes.len().max(1).div_ceil(shard_size);
    let mut shards = Vec::with_capacity(total);
    if bytes.is_empty() {
        shards.push(Shard { object_id: object_id.into(), index: 0, total_shards: 1, offset: 0, bytes: Vec::new(), checksum: checksum(&[]) });
    } else {
        for (index, chunk) in bytes.chunks(shard_size).enumerate() {
            let offset = index * shard_size;
            shards.push(Shard { object_id: object_id.into(), index, total_shards: total, offset, bytes: chunk.to_vec(), checksum: checksum(chunk) });
        }
    }
    Ok(shards)
}

pub fn reassemble(shards: &[Shard]) -> Result<Vec<u8>, String> {
    if shards.is_empty() { return Err("no shards supplied".into()); }
    let object_id = &shards[0].object_id;
    let total = shards[0].total_shards;
    if total != shards.len() { return Err("shard count does not match declared total".into()); }
    let mut ordered = vec![None; total];
    for shard in shards {
        if &shard.object_id != object_id || shard.total_shards != total { return Err("mixed object IDs or shard layouts".into()); }
        if shard.index >= total { return Err("shard index out of range".into()); }
        if checksum(&shard.bytes) != shard.checksum { return Err(format!("checksum mismatch on shard {}", shard.index)); }
        if ordered[shard.index].is_some() { return Err(format!("duplicate shard {}", shard.index)); }
        ordered[shard.index] = Some(shard);
    }
    let mut output = Vec::new();
    for (index, entry) in ordered.into_iter().enumerate() {
        let shard = entry.ok_or_else(|| format!("missing shard {index}"))?;
        if shard.offset != output.len() { return Err(format!("non-contiguous offset on shard {index}")); }
        output.extend_from_slice(&shard.bytes);
    }
    Ok(output)
}

/// Bounded in-process cache for immutable memory shards. The oldest accessed
/// shard is evicted first; callers retain object metadata outside this cache.
pub struct ShardCache {
    max_bytes: usize,
    used_bytes: usize,
    entries: HashMap<(String, usize), StoredShard>,
    lru: VecDeque<(String, usize)>,
}
impl ShardCache {
    pub fn new(max_bytes: usize) -> Self {
        Self { max_bytes, used_bytes: 0, entries: HashMap::new(), lru: VecDeque::new() }
    }
    pub fn used_bytes(&self) -> usize { self.used_bytes }
    pub fn len(&self) -> usize { self.entries.len() }
    pub fn is_empty(&self) -> bool { self.entries.is_empty() }
    pub fn get(&mut self, object_id: &str, index: usize) -> Option<&Shard> {
        let key = (object_id.to_string(), index);
        if !self.entries.contains_key(&key) { return None; }
        self.lru.retain(|k| k != &key);
        self.lru.push_back(key.clone());
        self.entries.get(&key).map(|v| &v.shard)
    }
    pub fn insert(&mut self, shard: Shard) -> Result<(), String> {
        if shard.bytes.len() > self.max_bytes { return Err("shard exceeds cache capacity".into()); }
        if checksum(&shard.bytes) != shard.checksum { return Err("refusing shard with invalid checksum".into()); }
        let key = (shard.object_id.clone(), shard.index);
        if let Some(old) = self.entries.remove(&key) { self.used_bytes -= old.shard.bytes.len(); }
        self.lru.retain(|k| k != &key);
        while self.used_bytes + shard.bytes.len() > self.max_bytes {
            let oldest = self.lru.pop_front().ok_or_else(|| "cache accounting inconsistency".to_string())?;
            if let Some(evicted) = self.entries.remove(&oldest) { self.used_bytes -= evicted.shard.bytes.len(); }
        }
        self.used_bytes += shard.bytes.len();
        self.entries.insert(key.clone(), StoredShard { shard });
        self.lru.push_back(key);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shards_reassemble_exactly_and_out_of_order() {
        let source = (0..251).map(|x| (x % 251) as u8).collect::<Vec<_>>();
        let mut shards = shard_object("weights.layer0", &source, 32).unwrap();
        shards.reverse();
        assert_eq!(reassemble(&shards).unwrap(), source);
    }

    #[test]
    fn empty_objects_round_trip() {
        let shards = shard_object("empty", &[], 64).unwrap();
        assert_eq!(reassemble(&shards).unwrap(), Vec::<u8>::new());
    }

    #[test]
    fn checksum_corruption_is_rejected() {
        let mut shards = shard_object("tensor", &[1,2,3,4], 2).unwrap();
        shards[0].bytes[0] ^= 0xff;
        assert!(reassemble(&shards).unwrap_err().contains("checksum"));
    }

    #[test]
    fn missing_and_duplicate_shards_are_rejected() {
        let shards = shard_object("tensor", &[1,2,3,4], 2).unwrap();
        assert!(reassemble(&shards[..1]).is_err());
        let duplicate = vec![shards[0].clone(), shards[0].clone()];
        assert!(reassemble(&duplicate).is_err());
    }

    #[test]
    fn cache_evicts_least_recently_used_shard() {
        let mut cache = ShardCache::new(4);
        let mut shards = shard_object("x", &[1,2,3,4,5,6], 2).unwrap();
        cache.insert(shards.remove(0)).unwrap();
        cache.insert(shards.remove(0)).unwrap();
        assert!(cache.get("x", 0).is_some());
        cache.insert(shards.remove(0)).unwrap();
        assert!(cache.get("x", 0).is_some());
        assert!(cache.get("x", 1).is_none());
        assert_eq!(cache.used_bytes(), 4);
    }
}
