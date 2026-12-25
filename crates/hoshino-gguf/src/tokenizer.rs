use crate::loader::{GgufFile, metadata_u64};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use tokenizers::{EncodeOptions, Tokenizer};

pub struct PromptTokenizer {
    tokenizer: Tokenizer,
    pub eos_id: u32,
}

impl PromptTokenizer {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let tokenizer = tokenizers::from_file(path)
            .map_err(|e| format!("failed to load tokenizer {}: {e}", path.display()))?;
        Ok(Self {
            tokenizer,
            eos_id: 248046,
        })
    }

    pub fn from_gguf(file: &GgufFile) -> Result<Self, String> {
        let spec = tokenizer_spec_from_gguf(file)?;
        let tokenizer = tokenizers::from_str(&spec.to_string())
            .map_err(|e| format!("failed to build tokenizer from GGUF: {e}"))?;
        Ok(Self {
            tokenizer,
            eos_id: metadata_u64(&file.metadata, "tokenizer.ggml.eos_token_id")
                .unwrap_or(248046) as u32,
        })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        let mut encodings = self
            .tokenizer
            .encode(text, &EncodeOptions::default())
            .wait()
            .map_err(|e| format!("tokenization failed: {e}"))?;
        let encoding = encodings
            .pop()
            .ok_or_else(|| "tokenizer returned no encodings".to_string())?;
        Ok(encoding.ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        self.tokenizer
            .decode(ids, &tokenizers::DecodeOptions::default())
            .unwrap_or_default()
    }
}

pub fn default_tokenizer_path() -> PathBuf {
    crate::model_path::cache_dir().join("Qwen3.5-4B").join("tokenizer.json")
}

fn tokenizer_spec_from_gguf(file: &GgufFile) -> Result<Value, String> {
    let tokens = array_strings(&file.metadata, "tokenizer.ggml.tokens")?;
    let merges = array_strings(&file.metadata, "tokenizer.ggml.merges")?;
    let mut vocab = BTreeMap::new();
    for (i, token) in tokens.iter().enumerate() {
        vocab.insert(token.clone(), i);
    }
    // Control tokens (`<|im_start|>`, `<|fim_middle|>`, ...) are ordinary
    // vocabulary entries in the GGUF, so without this list the BPE model
    // splits them into `<` `|` `im` ..., and both prompt templating and
    // decoding come out wrong.
    let mut added_tokens = Vec::new();
    for (i, token) in tokens.iter().enumerate() {
        if is_control_token(token) {
            added_tokens.push(json!({
                "id": i,
                "content": token,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": false,
            }));
        }
    }
    Ok(json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": null,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": false
        },
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": false
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "vocab": vocab,
            "merges": merges
        }
    }))
}

/// Chat/FIM control tokens: `<|im_start|>`, `<|endoftext|>`, `<|fim_prefix|>`.
fn is_control_token(token: &str) -> bool {
    token.starts_with("<|") && token.ends_with("|>")
}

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_golden_prompt() {
        let path = default_tokenizer_path();
        if !path.is_file() {
            eprintln!("skipping: {} absent", path.display());
            return;
        }
        let tok = PromptTokenizer::from_file(&path).expect("load tokenizer");
        let ids = tok.encode("The capital of France is").expect("encode");
        assert_eq!(ids, vec![760, 6511, 314, 9338, 369]);
    }

    #[test]
    fn control_tokens_are_single_ids() {
        let path = PathBuf::from("/mnt/scratch/hf/hub/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf");
        if !path.is_file() {
            eprintln!("skipping: {} absent", path.display());
            return;
        }
        let file = crate::loader::open_gguf(&path).expect("open GGUF");
        let tok = PromptTokenizer::from_gguf(&file).expect("build from GGUF");
        let prompt = "<|im_start|>user\nhi<|im_end|>\n";
        let ids = tok.encode(prompt).expect("encode");
        // <|im_start|> and <|im_end|> are vocabulary entries, not BPE splits:
        // one id each, so the markers do not expand into `<`, `|`, `im`, ...
        assert_eq!(ids.first(), Some(&248045), "ids={ids:?}");
        assert_eq!(ids.get(4), Some(&248046), "ids={ids:?}");
        assert_eq!(tok.decode(&ids), prompt);
    }

    #[test]
    fn gguf_spec_builds_vocab() {
        let path = PathBuf::from("/mnt/scratch/hf/hub/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf");
        if !path.is_file() {
            eprintln!("skipping: {} absent", path.display());
            return;
        }
        let file = crate::loader::open_gguf(&path).expect("open GGUF");
        let tok = PromptTokenizer::from_gguf(&file).expect("build from GGUF");
        let ids = tok.encode("hello").expect("encode");
        assert!(!ids.is_empty());
    }
}
