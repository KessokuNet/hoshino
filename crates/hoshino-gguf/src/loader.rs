use gguf_rs::get_gguf_container_array_size;
use hoshino_num::ggml as ggml_kind;
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub const TOKENIZER_ARRAY_BOUND: u64 = 1_000_000;

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub kind: u32,
    pub shape: Vec<u64>,
    pub offset: u64,
    pub size: u64,
}

pub struct GgufFile {
    pub path: PathBuf,
    pub metadata: BTreeMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    pub data_offset: u64,
}

pub fn open_gguf(path: &Path) -> Result<GgufFile, String> {
    let mut container =
        get_gguf_container_array_size(&path.to_string_lossy(), TOKENIZER_ARRAY_BOUND)
            .map_err(|e| format!("failed to open GGUF {}: {e}", path.display()))?;
    let model = container
        .decode()
        .map_err(|e| format!("failed to decode GGUF {}: {e}", path.display()))?;
    let tensors = model
        .tensors()
        .iter()
        .map(|t| TensorInfo {
            name: t.name.clone(),
            kind: t.kind,
            shape: t.shape.clone(),
            offset: t.offset,
            size: t.size,
        })
        .collect();
    Ok(GgufFile {
        path: path.to_path_buf(),
        metadata: model.metadata().clone(),
        tensors,
        data_offset: model.data_offset(),
    })
}

pub fn metadata_str<'a>(metadata: &'a BTreeMap<String, Value>, key: &str) -> Option<&'a str> {
    metadata.get(key).and_then(Value::as_str)
}

pub fn metadata_u64(metadata: &BTreeMap<String, Value>, key: &str) -> Option<u64> {
    metadata.get(key).and_then(Value::as_u64)
}

impl GgufFile {
    /// The `tokenizer.ggml.tokens` array: the model's vocabulary, in id order.
    pub fn vocab(&self) -> Result<Vec<String>, String> {
        array_strings(&self.metadata, "tokenizer.ggml.tokens")
    }

    /// The `tokenizer.ggml.merges` array, in rank order.
    pub fn merges(&self) -> Result<Vec<String>, String> {
        array_strings(&self.metadata, "tokenizer.ggml.merges")
    }

    /// The `tokenizer.chat_template` jinja source, when the GGUF carries one.
    pub fn chat_template(&self) -> Option<&str> {
        metadata_str(&self.metadata, "tokenizer.chat_template")
    }

    /// End-of-sequence token id (`tokenizer.ggml.eos_token_id`).
    pub fn eos_id(&self) -> Option<u32> {
        metadata_u64(&self.metadata, "tokenizer.ggml.eos_token_id").map(|v| v as u32)
    }
}

/// A `tokenizer.ggml.*` array of strings; fails when it is missing (gguf-rs
/// truncates arrays by default, so a short array must not be read as complete).
fn array_strings(metadata: &BTreeMap<String, Value>, key: &str) -> Result<Vec<String>, String> {
    let arr = metadata
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("tokenizer array {key} is missing or incomplete"))?;
    arr.iter()
        .map(|v| v.as_str().map(str::to_string))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| format!("tokenizer array {key} contains a non-string entry"))
}

pub fn validate_qwen35_q4_k_m(file: &GgufFile) -> Result<(), String> {
    let family = metadata_str(&file.metadata, "general.architecture")
        .ok_or("GGUF is missing general.architecture")?;
    if family != "qwen35" {
        return Err(format!(
            "unsupported model architecture '{family}', expected qwen35"
        ));
    }
    let file_type = metadata_u64(&file.metadata, "general.file_type")
        .ok_or("GGUF is missing general.file_type")?;
    let folded = file.metadata.contains_key("prism.hadamard.version");
    let q2 = file
        .tensors
        .iter()
        .any(|t| t.kind == ggml_kind::Q2_0 || t.kind == ggml_kind::PQ2_0);
    // Q4_K_M stays the checked path. Q2_0 / PQ2_0 (and a folded basis, which
    // those files carry) are the other weights this arch runs.
    if file_type != 15 && !q2 && !folded {
        return Err(format!(
            "unsupported quantization file_type {file_type}, expected 15 (Q4_K_M)"
        ));
    }
    for tensor in &file.tensors {
        if !matches!(
            tensor.kind,
            ggml_kind::F32
                | ggml_kind::F16
                | ggml_kind::Q8_0
                | ggml_kind::Q2_0
                | ggml_kind::PQ2_0
                | ggml_kind::Q4_K
                | ggml_kind::Q5_K
                | ggml_kind::Q6_K
        ) {
            return Err(format!(
                "tensor {} uses unsupported GGML type {}",
                tensor.name, tensor.kind
            ));
        }
    }
    Ok(())
}

impl TensorInfo {
    /// Packed bytes per block (or per element for scalar kinds), from hoshino-num.
    pub fn block_bytes(&self) -> Option<usize> {
        hoshino_num::block_bytes(self.kind)
    }
}

impl GgufFile {
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    pub fn read_tensor_bytes(&self, name: &str) -> Result<Vec<u8>, String> {
        let info = self
            .tensor(name)
            .ok_or_else(|| format!("tensor {name} not found"))?;
        read_range(&self.path, self.data_offset + info.offset, info.size)
    }

    pub fn read_tensor_bytes_at(&self, info: &TensorInfo) -> Result<Vec<u8>, String> {
        read_range(&self.path, self.data_offset + info.offset, info.size)
    }
}

fn read_range(path: &Path, offset: u64, size: u64) -> Result<Vec<u8>, String> {
    let mut file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| format!("seek {}: {e}", path.display()))?;
    let mut buf = vec![0u8; size as usize];
    file.read_exact(&mut buf)
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    Ok(buf)
}
