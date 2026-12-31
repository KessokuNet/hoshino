use hoshino_gguf::GgufFile;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use tokenizers::{EncodeOptions, Tokenizer};

pub struct PromptTokenizer {
    tokenizer: Tokenizer,
    pub eos_id: u32,
    pub bos_id: u32,
}

impl PromptTokenizer {
    /// Build from a `tokenizer.json` document (tests, or a cached repo file).
    pub fn from_json(spec: &str) -> Result<Self, String> {
        let tokenizer = tokenizers::from_str(spec)
            .map_err(|e| format!("failed to load tokenizer json: {e}"))?;
        Ok(Self {
            tokenizer,
            eos_id: 248046,
            bos_id: 0,
        })
    }

    pub fn from_file(path: &Path) -> Result<Self, String> {
        let tokenizer = tokenizers::from_file(path)
            .map_err(|e| format!("failed to load tokenizer {}: {e}", path.display()))?;
        Ok(Self {
            tokenizer,
            eos_id: 248046,
            bos_id: 0,
        })
    }

    pub fn from_gguf(file: &GgufFile) -> Result<Self, String> {
        let spec = tokenizer_spec_from_gguf(file)?;
        let tokenizer = tokenizers::from_str(&spec.to_string())
            .map_err(|e| format!("failed to build tokenizer from GGUF: {e}"))?;
        Ok(Self {
            tokenizer,
            eos_id: file.eos_id().unwrap_or(248046),
            bos_id: file.bos_id().unwrap_or(0),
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

    /// The text one id stands for. The vocabulary entry is byte-level
    /// (`Ġhello`), so the decoder is asked first; a token that decodes to
    /// nothing (an incomplete byte sequence, a control token) falls back to
    /// its stored spelling.
    pub fn token_text(&self, id: u32) -> String {
        let decoded = self.decode(&[id]);
        if decoded.is_empty() {
            self.tokenizer.id_to_token(id).unwrap_or_default()
        } else {
            decoded
        }
    }

    pub fn bos_token(&self) -> String {
        self.tokenizer.id_to_token(self.bos_id).unwrap_or_default()
    }

    pub fn eos_token(&self) -> String {
        self.tokenizer.id_to_token(self.eos_id).unwrap_or_default()
    }
}

/// Optional `tokenizer.json` next to the model, used by tests that need a
/// tokenizer without a GGUF.
pub fn default_tokenizer_path() -> PathBuf {
    std::env::var_os("HOSHINO_TOKENIZER_JSON")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/dev/null"))
}

fn tokenizer_spec_from_gguf(file: &GgufFile) -> Result<Value, String> {
    let tokens = file.vocab()?;
    let merges = file.merges()?;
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
        let path = PathBuf::from(match std::env::var("HOSHINO_Q4K_GGUF") {
            Ok(p) => p,
            Err(_) => return,
        });
        if !path.is_file() {
            eprintln!("skipping: {} absent", path.display());
            return;
        }
        let file = hoshino_gguf::open_gguf(&path).expect("open GGUF");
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
        let path = PathBuf::from(match std::env::var("HOSHINO_Q4K_GGUF") {
            Ok(p) => p,
            Err(_) => return,
        });
        if !path.is_file() {
            eprintln!("skipping: {} absent", path.display());
            return;
        }
        let file = hoshino_gguf::open_gguf(&path).expect("open GGUF");
        let tok = PromptTokenizer::from_gguf(&file).expect("build from GGUF");
        let ids = tok.encode("hello").expect("encode");
        assert!(!ids.is_empty());
    }
}
