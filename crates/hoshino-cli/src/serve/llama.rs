//! llama-server's native lane: the legacy `/completion` objects, `/props` and
//! `/slots`.
//!
//! A client written against `llama-server` reads these and not the OpenAI
//! shapes, so the keys are kept identical to llama.cpp's (`server-task.cpp`
//! `to_json_non_oaicompat`, `server-context.cpp` `get_res_props`). Nothing here
//! touches the engine: the handlers pass in what the run reported, and every
//! builder is a pure function of that.

use hoshino_core::SampleParams;
use hoshino_core::arch::{GenReport, Token};
use hoshino_text::PromptTokenizer;
use serde_json::{Value, json};

use crate::serve::registry::ModelContext;

/// `stop_type` for a run that ended on `stop`.
///
/// llama distinguishes the antiprompt that matched (`word`) from a natural end
/// (`eos`) and from running out of budget (`limit`). A run still going, which
/// only a progress frame can be, is `none`.
pub fn stop_type(stop: hoshino_core::StopReason, stopped_word: &str) -> &'static str {
    match stop {
        _ if !stopped_word.is_empty() => "word",
        hoshino_core::StopReason::Eos => "eos",
        hoshino_core::StopReason::MaxTokens => "limit",
        hoshino_core::StopReason::Cancelled => "none",
    }
}

/// The `timings` object: prompt and decode cost, split the way llama splits it.
pub fn timings(rep: &GenReport) -> Value {
    let prompt_n = rep.prompt_tokens;
    let predicted_n = rep.gen_tokens();
    let prompt_ms = rep.prefill_ms;
    let predicted_ms = rep.decode_ms_per_tok * predicted_n as f64;
    json!({
        "prompt_n": prompt_n,
        "prompt_ms": prompt_ms,
        "prompt_per_token_ms": ratio(prompt_ms, prompt_n),
        "prompt_per_second": per_second(ratio(prompt_ms, prompt_n)),
        "predicted_n": predicted_n,
        "predicted_ms": predicted_ms,
        "predicted_per_token_ms": rep.decode_ms_per_tok,
        "predicted_per_second": rep.decode_tok_s,
    })
}

fn ratio(ms: f64, n: usize) -> f64 {
    if n == 0 { 0.0 } else { ms / n as f64 }
}

fn per_second(per_token_ms: f64) -> f64 {
    if per_token_ms > 0.0 {
        1000.0 / per_token_ms
    } else {
        0.0
    }
}

/// The settings a request implied, echoed back the way llama echoes them.
///
/// Key order and the neutral values for samplers hoshino does not implement are
/// llama's: a client that greps for `mirostat` finds it, reporting zero, which
/// is also the truth here.
pub fn generation_settings(
    sample: &SampleParams,
    max_tokens: usize,
    stop: &[String],
    n_probs: usize,
    stream: bool,
) -> Value {
    let bias: Vec<Value> = sample
        .logit_bias
        .iter()
        .map(|(id, bias)| json!([id, bias]))
        .collect();
    // Built as pairs rather than one `json!` object: the literal is large
    // enough to blow the macro's recursion limit.
    let entries: Vec<(&str, Value)> = vec![
        ("seed", json!(sample.seed.map(|s| s as i64).unwrap_or(-1))),
        ("temperature", json!(sample.temperature)),
        ("dynatemp_range", json!(0.0)),
        ("dynatemp_exponent", json!(1.0)),
        ("top_k", json!(sample.top_k)),
        ("top_p", json!(sample.top_p)),
        ("min_p", json!(sample.min_p)),
        ("top_n_sigma", json!(-1.0)),
        ("xtc_probability", json!(0.0)),
        ("xtc_threshold", json!(0.1)),
        ("typical_p", json!(sample.typical_p)),
        ("repeat_last_n", json!(sample.repeat_last_n)),
        ("repeat_penalty", json!(sample.repeat_penalty)),
        ("presence_penalty", json!(sample.presence_penalty)),
        ("frequency_penalty", json!(sample.frequency_penalty)),
        ("dry_multiplier", json!(0.0)),
        ("dry_base", json!(1.75)),
        ("dry_allowed_length", json!(2)),
        ("dry_penalty_last_n", json!(0)),
        ("dry_sequence_breakers", json!(["\n", ":", "\"", "*"])),
        ("mirostat", json!(0)),
        ("mirostat_tau", json!(5.0)),
        ("mirostat_eta", json!(0.1)),
        ("adaptive_target", json!(0.0)),
        ("adaptive_decay", json!(1.0)),
        ("stop", json!(stop)),
        ("max_tokens", json!(max_tokens)),
        ("n_predict", json!(max_tokens)),
        ("n_keep", json!(0)),
        ("n_discard", json!(0)),
        ("ignore_eos", json!(sample.ignore_eos)),
        ("stream", json!(stream)),
        ("logit_bias", json!(bias)),
        ("n_probs", json!(n_probs)),
        ("min_keep", json!(0)),
        ("grammar", json!("")),
        ("grammar_lazy", json!(false)),
        ("grammar_triggers", json!([])),
        ("preserved_tokens", json!([])),
        ("chat_format", json!("chatml")),
        ("reasoning_format", json!("auto")),
        ("reasoning_in_content", json!(false)),
        ("generation_prompt", json!("")),
        (
            "samplers",
            json!(["top_k", "typ_p", "top_p", "min_p", "temp"]),
        ),
        ("timings_per_token", json!(false)),
        ("post_sampling_probs", json!(false)),
        ("backend_sampling", json!(false)),
        ("lora", json!([])),
    ];
    Value::Object(
        entries
            .into_iter()
            .map(|(key, value)| (key.to_string(), value))
            .collect(),
    )
}

/// `completion_probabilities`: one entry per emitted token with the
/// alternatives it beat, in llama's `{id, token, bytes, logprob, top_logprobs}`
/// shape. Empty when the request asked for no probabilities.
///
/// A token that rode in from a cached prefix was never scored here, so it is
/// reported at `f32::MIN`, the same stand-in llama uses for a `-inf` logprob.
pub fn completion_probabilities(tokens: &[Token], tokenizer: &PromptTokenizer) -> Value {
    if tokens.iter().all(|t| t.logprob.is_none()) {
        return Value::Null;
    }
    let entries: Vec<Value> = tokens
        .iter()
        .map(|t| match &t.logprob {
            Some(lp) => json!({
                "id": t.id,
                "token": tokenizer.token_text(t.id),
                "bytes": tokenizer.token_text(t.id).into_bytes(),
                "logprob": finite(lp.logprob),
                "top_logprobs": candidates(&lp.top, tokenizer),
            }),
            None => json!({
                "id": t.id,
                "token": tokenizer.token_text(t.id),
                "bytes": tokenizer.token_text(t.id).into_bytes(),
                "logprob": f32::MIN,
                "top_logprobs": [],
            }),
        })
        .collect();
    Value::Array(entries)
}

fn candidates(top: &[(u32, f32)], tokenizer: &PromptTokenizer) -> Vec<Value> {
    top.iter()
        .map(|(id, logprob)| {
            let text = tokenizer.token_text(*id);
            json!({
                "id": id,
                "token": text,
                "bytes": text.into_bytes(),
                "logprob": finite(*logprob),
            })
        })
        .collect()
}

/// JSON has no infinities; llama writes `-inf` as the lowest f32.
fn finite(p: f32) -> f32 {
    if p.is_finite() { p } else { f32::MIN }
}

/// A streamed progress frame. `stop` is the only field that differs from the
/// closing object, so a client buffering frames sees the same keys throughout.
pub fn progress(content: &str, tokens_predicted: usize, tokens_evaluated: usize) -> Value {
    json!({
        "index": 0,
        "content": content,
        "tokens": [],
        "stop": false,
        "id_slot": 0,
        "tokens_predicted": tokens_predicted,
        "tokens_evaluated": tokens_evaluated,
    })
}

/// Everything the closing object reports. Assembled by the handler so the
/// shape lives in one place instead of in two branches.
pub struct Final {
    pub model: String,
    pub content: String,
    pub prompt: String,
    /// Generated ids, returned only when the request asked for `return_tokens`.
    pub tokens: Vec<u32>,
    pub prompt_tokens: usize,
    pub predicted: usize,
    pub stop_type: String,
    pub stopping_word: String,
    pub generation_settings: Value,
    pub timings: Value,
    pub completion_probabilities: Value,
    pub has_new_line: bool,
}

impl Final {
    /// llama's non-OAI completion object, shared by the streamed close and the
    /// one-shot response.
    pub fn json(&self) -> Value {
        let mut out = json!({
            "index": 0,
            "content": self.content,
            "tokens": self.tokens,
            "id_slot": 0,
            "stop": true,
            "model": self.model,
            "tokens_predicted": self.predicted,
            "tokens_evaluated": self.prompt_tokens,
            "generation_settings": self.generation_settings,
            "prompt": self.prompt,
            "has_new_line": self.has_new_line,
            "truncated": false,
            "stop_type": self.stop_type,
            "stopping_word": self.stopping_word,
            "tokens_cached": self.prompt_tokens,
            "timings": self.timings,
        });
        if !self.completion_probabilities.is_null() {
            out["completion_probabilities"] = self.completion_probabilities.clone();
        }
        out
    }
}

/// `GET /props`: what a client needs before it can talk to the model — the chat
/// template in particular, which SillyTavern hashes to decide cache reuse.
pub fn props(model: &ModelContext, ctx: usize, total_slots: usize) -> Value {
    json!({
        "default_generation_settings": {
            "params": generation_settings(&SampleParams::greedy(), 0, &[], 0, false),
            "n_ctx": ctx,
        },
        "total_slots": total_slots,
        "model_alias": model.id,
        "model_ftype": "",
        "model_path": model.path.display().to_string(),
        "modalities": {"vision": false, "video": false, "audio": false},
        "media_marker": "",
        "endpoint_slots": "/slots",
        "endpoint_props": "/props",
        "endpoint_metrics": "",
        "ui": false,
        "ui_settings": {},
        "chat_template": model.template.source(),
        "chat_template_caps": {
            "supports_tools": false,
            "supports_parallel_tool_calls": false,
            "supports_system_role": true,
            "supports_vision": false,
            "supports_audio": false,
            "supports_video": false,
        },
        "bos_token": model.tokenizer.bos_token(),
        "eos_token": model.eos_token,
        "build_info": concat!("hoshino ", env!("CARGO_PKG_VERSION")),
        "is_sleeping": false,
        "cors_proxy_enabled": false,
    })
}

/// `GET /slots`: one entry per model the engine holds on the device.
///
/// llama-server numbers its slots because it runs several conversations at
/// once; here a slot is a resident model, since the engine runs one generation
/// at a time and keeps several models loaded.
pub fn resident(id: usize, model: &str, ctx: usize, busy: bool) -> Value {
    json!({
        "id": id,
        "model": model,
        "n_ctx": ctx,
        "speculative": false,
        "is_processing": busy,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use hoshino_core::StopReason;
    use hoshino_core::sample::TokenLogprob;

    fn tokenizer() -> PromptTokenizer {
        let spec = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
            "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
                      "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false,
                      "vocab": {"a": 0, "b": 1, "ab": 2, "<unk>": 3}, "merges": ["a b"]}
        }"#;
        PromptTokenizer::from_json(spec).unwrap()
    }

    #[test]
    fn a_matched_antiprompt_outranks_the_stop_reason() {
        assert_eq!(stop_type(StopReason::Eos, "\nUser:"), "word");
        assert_eq!(stop_type(StopReason::Eos, ""), "eos");
        assert_eq!(stop_type(StopReason::MaxTokens, ""), "limit");
        assert_eq!(stop_type(StopReason::Cancelled, ""), "none");
    }

    #[test]
    fn timings_divide_the_prompt_cost_per_token() {
        let rep = GenReport {
            prompt_tokens: 200,
            prefill_ms: 400.0,
            decode_ms_per_tok: 12.5,
            decode_tok_s: 80.0,
            tokens: vec![Token::plain(0), Token::plain(1)],
            ..GenReport::new(200)
        };
        let t = timings(&rep);
        assert_eq!(t["prompt_n"], 200);
        assert_eq!(t["prompt_per_token_ms"], 2.0);
        assert_eq!(t["prompt_per_second"], 500.0);
        assert_eq!(t["predicted_n"], 2);
        assert_eq!(t["predicted_ms"], 25.0);
    }

    #[test]
    fn probabilities_carry_the_chosen_token_and_its_rivals() {
        let mut chosen = Token::plain(2);
        chosen.logprob = Some(TokenLogprob {
            logprob: -0.5,
            top: vec![(2, -0.5), (0, -1.5)],
        });
        let out = completion_probabilities(&[chosen], &tokenizer());
        assert_eq!(out[0]["id"], 2);
        assert_eq!(out[0]["token"], "ab");
        assert_eq!(out[0]["logprob"], -0.5);
        assert_eq!(out[0]["top_logprobs"][1]["token"], "a");
        assert_eq!(out[0]["top_logprobs"][1]["logprob"], -1.5);
    }

    #[test]
    fn no_logprobs_means_no_probability_array() {
        let out = completion_probabilities(&[Token::plain(1)], &tokenizer());
        assert!(out.is_null());
    }

    #[test]
    fn the_props_template_is_the_jinja_source() {
        let t = hoshino_chat::ChatTemplate::new("{{ messages|length }}".into()).unwrap();
        assert_eq!(t.source(), "{{ messages|length }}");
    }
}
