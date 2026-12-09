//! Zero-copy safetensors reader (mmap per shard, header-only parse); copied from big/q38c/src/st.rs.
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct TInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub file: usize,
    pub start: usize,
    pub end: usize,
}

pub struct Store {
    pub dir: PathBuf,
    pub maps: Vec<Mmap>,
    pub t: HashMap<String, TInfo>,
}

impl Store {
    pub fn open(dir: &Path) -> Store {
        let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().map(|x| x == "safetensors").unwrap_or(false))
            .collect();
        files.sort();
        let (mut maps, mut t) = (vec![], HashMap::new());
        for (fi, f) in files.iter().enumerate() {
            let m = unsafe { Mmap::map(&File::open(f).unwrap()).unwrap() };
            let n = u64::from_le_bytes(m[..8].try_into().unwrap()) as usize;
            let h: serde_json::Value = serde_json::from_slice(&m[8..8 + n]).unwrap();
            for (k, v) in h.as_object().unwrap() {
                if k == "__metadata__" {
                    continue;
                }
                let o = v["data_offsets"].as_array().unwrap();
                t.insert(
                    k.clone(),
                    TInfo {
                        dtype: v["dtype"].as_str().unwrap().into(),
                        shape: v["shape"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|x| x.as_u64().unwrap() as usize)
                            .collect(),
                        file: fi,
                        start: 8 + n + o[0].as_u64().unwrap() as usize,
                        end: 8 + n + o[1].as_u64().unwrap() as usize,
                    },
                );
            }
            maps.push(m);
        }
        Store {
            dir: dir.into(),
            maps,
            t,
        }
    }
    pub fn bytes(&self, name: &str) -> &[u8] {
        let i = self
            .t
            .get(name)
            .unwrap_or_else(|| panic!("tensor {name} not found"));
        &self.maps[i.file][i.start..i.end]
    }
    pub fn info(&self, name: &str) -> &TInfo {
        &self.t[name]
    }
}

/// the lm_head of the model directory in the q38c packed layout: (qs [V*2560] bytes, sb [V*40] = s | b << 16)
pub fn lm_head(dir: &Path) -> (Vec<u8>, Vec<u32>) {
    let s = Store::open(dir);
    let q = s.bytes("language_model.lm_head.weight");
    let (sc, bi) = (
        s.bytes("language_model.lm_head.scales"),
        s.bytes("language_model.lm_head.biases"),
    );
    assert_eq!(
        q.len(),
        super::V * super::D,
        "lm_head is not 8-bit [V, 2560]"
    );
    assert_eq!(sc.len(), super::V * super::NG * 2);
    let sb = (0..super::V * super::NG)
        .map(|g| {
            u16::from_le_bytes([sc[2 * g], sc[2 * g + 1]]) as u32
                | (u16::from_le_bytes([bi[2 * g], bi[2 * g + 1]]) as u32) << 16
        })
        .collect();
    (q.to_vec(), sb)
}
