//! GPT-2 byte map, HuggingFace merge-table builder, and `O(L log L)` integer-ID BPE heap merge.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use crate::error::{Result, TokenizerError};
use serde_json::Value;

use super::{AddedToken, BpeTokenizer};

/// Build the GPT-2 reversible byte-to-Unicode-char bijection tables.
pub fn build_gpt2_byte_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| u32::from(b)).collect();
    let mut n = 0u32;
    for b in 0u16..=255u16 {
        let bb = b as u8;
        if !bs.contains(&bb) {
            bs.push(bb);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2c = ['\0'; 256];
    let mut c2b = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs) {
        if let Some(ch) = char::from_u32(c) {
            b2c[usize::from(b)] = ch;
            c2b.insert(ch, b);
        }
    }
    (b2c, c2b)
}

pub(super) type AddedTables = (Vec<AddedToken>, HashMap<u32, (String, bool)>, [bool; 256]);

pub(super) fn parse_added_tokens(
    root: &Value,
    vocab: &mut HashMap<String, u32>,
    id_to_token: &mut HashMap<u32, String>,
) -> Result<AddedTables> {
    let mut added_tokens = Vec::new();
    let mut added_by_id = HashMap::new();
    let mut added_first_byte = [false; 256];
    if let Some(arr) = root.get("added_tokens").and_then(Value::as_array) {
        for entry in arr {
            let raw_id = entry
                .get("id")
                .and_then(Value::as_u64)
                .ok_or_else(|| TokenizerError::Tokenizer("added_token missing id".into()))?;
            let id = u32::try_from(raw_id).map_err(|_| {
                TokenizerError::Tokenizer(format!("added_token id {raw_id} exceeds u32::MAX"))
            })?;
            let content = entry
                .get("content")
                .and_then(Value::as_str)
                .ok_or_else(|| TokenizerError::Tokenizer("added_token missing content".into()))?
                .to_string();
            let special = entry
                .get("special")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if !content.is_empty() {
                added_first_byte[usize::from(content.as_bytes()[0])] = true;
                added_tokens.push(AddedToken {
                    id,
                    content: content.clone(),
                    special,
                });
                added_by_id.insert(id, (content.clone(), special));
                vocab.entry(content.clone()).or_insert(id);
                id_to_token.entry(id).or_insert(content);
            }
        }
    }
    added_tokens.sort_by(|a, b| b.content.len().cmp(&a.content.len()).then(a.id.cmp(&b.id)));
    Ok((added_tokens, added_by_id, added_first_byte))
}

pub(super) struct CompiledMergeTables {
    pub(super) pair_merges: HashMap<u64, (u32, u32)>,
    pub(super) byte_sym: [u32; 256],
    pub(super) sym_to_token: Vec<Option<u32>>,
    pub(super) sym_fallback: HashMap<u32, Vec<u32>>,
}

pub(super) fn build_merge_tables(
    model: &Value,
    vocab: &HashMap<String, u32>,
    byte_to_char: &[char; 256],
    unk_id: Option<u32>,
) -> Result<CompiledMergeTables> {
    let merge_arr = model.get("merges").and_then(Value::as_array);
    let est_syms = 256 + merge_arr.map_or(0, Vec::len);
    let mut sym_to_id: HashMap<String, u32> = HashMap::with_capacity(est_syms);
    let mut id_to_sym: Vec<String> = Vec::with_capacity(est_syms);
    let intern = |s: &str, s2i: &mut HashMap<String, u32>, i2s: &mut Vec<String>| -> u32 {
        if let Some(&id) = s2i.get(s) {
            return id;
        }
        let id = i2s.len() as u32;
        let owned = s.to_string();
        s2i.insert(owned.clone(), id);
        i2s.push(owned);
        id
    };

    let mut byte_sym = [0u32; 256];
    for b in 0..256usize {
        let mut tmp = [0u8; 4];
        let s = byte_to_char[b].encode_utf8(&mut tmp);
        byte_sym[b] = intern(s, &mut sym_to_id, &mut id_to_sym);
    }

    let mut pair_merges: HashMap<u64, (u32, u32)> =
        HashMap::with_capacity(merge_arr.map_or(0, Vec::len));
    if let Some(arr) = merge_arr {
        for (rank, entry) in arr.iter().enumerate() {
            let pair_opt = if let Some(s) = entry.as_str() {
                s.split_once(' ')
            } else if let Some(pair) = entry.as_array() {
                if pair.len() == 2 {
                    pair[0].as_str().zip(pair[1].as_str())
                } else {
                    None
                }
            } else {
                None
            };
            if let Some((a, b)) = pair_opt {
                let aid = intern(a, &mut sym_to_id, &mut id_to_sym);
                let bid = intern(b, &mut sym_to_id, &mut id_to_sym);
                let mut ab = String::with_capacity(a.len() + b.len());
                ab.push_str(a);
                ab.push_str(b);
                let abid = intern(&ab, &mut sym_to_id, &mut id_to_sym);
                let rank_u32 = u32::try_from(rank).map_err(|_| {
                    TokenizerError::Tokenizer(format!("merge rank {rank} exceeds u32::MAX"))
                })?;
                pair_merges
                    .entry((u64::from(aid) << 32) | u64::from(bid))
                    .or_insert((rank_u32, abid));
            }
        }
    }

    let mut sym_to_token: Vec<Option<u32>> = Vec::with_capacity(id_to_sym.len());
    let mut sym_fallback: HashMap<u32, Vec<u32>> = HashMap::new();
    for (sid, sym) in id_to_sym.iter().enumerate() {
        if let Some(&tid) = vocab.get(sym) {
            sym_to_token.push(Some(tid));
        } else {
            sym_to_token.push(None);
            let mut fb = Vec::new();
            let mut tmp = [0u8; 4];
            for ch in sym.chars() {
                let s = ch.encode_utf8(&mut tmp);
                if let Some(&id) = vocab.get(s) {
                    fb.push(id);
                } else if let Some(unk) = unk_id {
                    fb.push(unk);
                }
            }
            if !fb.is_empty() {
                sym_fallback.insert(sid as u32, fb);
            }
        }
    }

    Ok(CompiledMergeTables {
        pair_merges,
        byte_sym,
        sym_to_token,
        sym_fallback,
    })
}

type MergeCandidate = (u32, usize, u32, usize, u32);

/// Reusable per-`encode` scratch buffers for `BpeTokenizer::bpe_encode_piece_into`.
#[derive(Default)]
pub(super) struct BpeScratch {
    sym: Vec<u32>,
    prev: Vec<i32>,
    next: Vec<i32>,
    alive: Vec<bool>,
    ver: Vec<u32>,
    heap: BinaryHeap<Reverse<MergeCandidate>>,
    batch: Vec<(usize, u32, usize, u32)>,
    merged_nodes: Vec<usize>,
}

impl BpeTokenizer {
    #[inline]
    pub(super) fn push_sym(&self, sym: u32, out: &mut Vec<u32>) {
        if let Some(tid) = self.sym_to_token[sym as usize] {
            out.push(tid);
        } else if let Some(fb) = self.sym_fallback.get(&sym) {
            out.extend_from_slice(fb);
        }
    }

    /// Integer-ID `O(L log L)` BPE merge using a doubly-linked list + batched-rank min-heap.
    pub(super) fn bpe_encode_piece_into(
        &self,
        piece: &str,
        out: &mut Vec<u32>,
        scratch: &mut BpeScratch,
    ) {
        let bytes = piece.as_bytes();
        let n = bytes.len();
        if n == 0 {
            return;
        }
        if n == 1 {
            self.push_sym(self.byte_sym[usize::from(bytes[0])], out);
            return;
        }
        let BpeScratch {
            sym,
            prev,
            next,
            alive,
            ver,
            heap,
            batch,
            merged_nodes,
        } = scratch;
        sym.clear();
        sym.extend(bytes.iter().map(|&b| self.byte_sym[usize::from(b)]));
        prev.clear();
        prev.extend((0..n).map(|i| i as i32 - 1));
        next.clear();
        next.extend((0..n).map(|i| if i + 1 < n { (i + 1) as i32 } else { -1 }));
        alive.clear();
        alive.resize(n, true);
        ver.clear();
        ver.resize(n, 0);
        heap.clear();
        batch.clear();
        merged_nodes.clear();
        for i in 0..(n - 1) {
            let key = (u64::from(sym[i]) << 32) | u64::from(sym[i + 1]);
            if let Some(&(rank, _)) = self.pair_merges.get(&key) {
                heap.push(Reverse((rank, i, 0, i + 1, 0)));
            }
        }
        while let Some(Reverse((rank, l0, lv0, r0, rv0))) = heap.pop() {
            if !alive[l0] || !alive[r0] || ver[l0] != lv0 || ver[r0] != rv0 || next[l0] != r0 as i32
            {
                continue;
            }
            let key0 = (u64::from(sym[l0]) << 32) | u64::from(sym[r0]);
            let Some(&(cur_rank, merged)) = self.pair_merges.get(&key0) else {
                continue;
            };
            if cur_rank != rank {
                continue;
            }
            batch.clear();
            batch.push((l0, lv0, r0, rv0));
            while let Some(&Reverse((prank, l, lv, r, rv))) = heap.peek() {
                if prank != rank {
                    break;
                }
                heap.pop();
                if alive[l] && alive[r] && ver[l] == lv && ver[r] == rv && next[l] == r as i32 {
                    batch.push((l, lv, r, rv));
                }
            }
            merged_nodes.clear();
            for &(l, lv, r, rv) in batch.iter() {
                if !alive[l] || !alive[r] || ver[l] != lv || ver[r] != rv || next[l] != r as i32 {
                    continue;
                }
                sym[l] = merged;
                ver[l] = ver[l].wrapping_add(1);
                alive[r] = false;
                let rr = next[r];
                next[l] = rr;
                if rr >= 0 {
                    prev[rr as usize] = l as i32;
                }
                merged_nodes.push(l);
            }
            for &l in merged_nodes.iter() {
                let pl = prev[l];
                if pl >= 0 {
                    let p = pl as usize;
                    let pk = (u64::from(sym[p]) << 32) | u64::from(sym[l]);
                    if let Some(&(prank, _)) = self.pair_merges.get(&pk) {
                        heap.push(Reverse((prank, p, ver[p], l, ver[l])));
                    }
                }
                let rr = next[l];
                if rr >= 0 {
                    let rru = rr as usize;
                    let nk = (u64::from(sym[l]) << 32) | u64::from(sym[rru]);
                    if let Some(&(nrank, _)) = self.pair_merges.get(&nk) {
                        heap.push(Reverse((nrank, l, ver[l], rru, ver[rru])));
                    }
                }
            }
        }
        let mut cur = 0i32;
        while cur >= 0 {
            let idx = cur as usize;
            self.push_sym(sym[idx], out);
            cur = next[idx];
        }
    }

    #[cfg(test)]
    pub(crate) fn encode_piece_sweep_ref(&self, piece: &str) -> Vec<u32> {
        let mut sym: Vec<u32> = piece
            .as_bytes()
            .iter()
            .map(|&b| self.byte_sym[usize::from(b)])
            .collect();
        while sym.len() > 1 {
            let mut best_rank = u32::MAX;
            let mut best_pair = (0u32, 0u32);
            let mut best_merged = 0u32;
            for w in sym.windows(2) {
                let key = (u64::from(w[0]) << 32) | u64::from(w[1]);
                if let Some(&(rank, merged)) = self.pair_merges.get(&key) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pair = (w[0], w[1]);
                        best_merged = merged;
                    }
                }
            }
            if best_rank == u32::MAX {
                break;
            }
            let mut next = Vec::with_capacity(sym.len());
            let mut i = 0usize;
            while i < sym.len() {
                if i + 1 < sym.len() && sym[i] == best_pair.0 && sym[i + 1] == best_pair.1 {
                    next.push(best_merged);
                    i += 2;
                } else {
                    next.push(sym[i]);
                    i += 1;
                }
            }
            sym = next;
        }
        let mut out = Vec::with_capacity(sym.len());
        for s in sym {
            self.push_sym(s, &mut out);
        }
        out
    }
}
