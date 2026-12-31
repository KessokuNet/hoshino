//! Incremental response parsers, one per model family.
//!
//! A parser turns decoded token text into [`Delta`]s of reasoning, visible
//! content and tool calls while holding back marker prefixes that may still
//! complete. The caller picks one with [`for_model`], or [`plain`] for
//! endpoints that return raw model text.

pub mod apertus;
pub mod cohere2moe;
pub mod deepseek;
pub mod functionary;
pub mod gemma4;
pub mod gigachat;
pub mod gpt_oss;
pub mod harmony_xml;
pub mod inkling;
pub mod k2_horizon;
pub mod kimi_k2;
pub mod kimi_k3;
pub mod lfm3;
pub mod ling3;
pub mod llm_jp_harmony;
pub mod minicpm5;
pub mod minimax_m3;
pub mod ministral3;
pub mod muse;
pub mod olala;
pub mod qwen35;
pub mod qwen3_coder;
mod tags;
pub mod translate_gemma;

use crate::stream::{ChatOutput, Delta};

/// Streaming parser for one chat format.
pub trait ResponseParser: Send {
    /// Feed a newly decoded piece of text and emit newly stable deltas.
    fn push(&mut self, piece: &str, on_delta: &mut dyn FnMut(Delta));
    /// Flush held-back markers and text at end of generation.
    fn finish(&mut self, on_delta: &mut dyn FnMut(Delta));
    /// Full decoded text seen so far, including markers.
    fn raw(&self) -> &str;
    /// Everything emitted so far.
    fn output(&self) -> &ChatOutput;
}

/// Select the parser for a model family's chat template.
pub fn for_model(
    family: &str,
    stops: Vec<String>,
    thinking: bool,
    prompt_opens: bool,
) -> Box<dyn ResponseParser> {
    match family {
        "apertus" => Box::new(apertus::ApertusParser::new(stops, thinking, prompt_opens)),
        "cohere2moe" => Box::new(cohere2moe::Cohere2MoeParser::new(
            stops,
            thinking,
            prompt_opens,
        )),
        "deepseek" | "deepseek_v3_2" | "deepseek_v4" => {
            Box::new(deepseek::DeepSeekParser::new(stops, thinking, prompt_opens))
        }
        "functionary" | "functionary_v3_2" => Box::new(functionary::FunctionaryParser::new(
            stops,
            thinking,
            prompt_opens,
        )),
        "gemma4" => Box::new(gemma4::Gemma4Parser::new(stops, thinking, prompt_opens)),
        "gigachat" | "gigachat_v3" => {
            Box::new(gigachat::GigaChatParser::new(stops, thinking, prompt_opens))
        }
        "gpt_oss" => Box::new(gpt_oss::GptOssParser::new(stops, thinking, prompt_opens)),
        "harmony_xml" => Box::new(harmony_xml::HarmonyXmlParser::new(
            stops,
            thinking,
            prompt_opens,
        )),
        "inkling" => Box::new(inkling::InklingParser::new(stops, thinking, prompt_opens)),
        "k2_horizon" => Box::new(k2_horizon::K2HorizonParser::new(
            stops,
            thinking,
            prompt_opens,
        )),
        "kimi_k2" => Box::new(kimi_k2::KimiK2Parser::new(stops, thinking, prompt_opens)),
        "kimi_k3" => Box::new(kimi_k3::KimiK3Parser::new(stops, thinking, prompt_opens)),
        "ling3" => Box::new(ling3::Ling3Parser::new(stops, thinking, prompt_opens)),
        "llm_jp_harmony" => Box::new(llm_jp_harmony::LlmJpHarmonyParser::new(
            stops,
            thinking,
            prompt_opens,
        )),
        "minicpm5" => Box::new(minicpm5::Minicpm5Parser::new(stops, thinking, prompt_opens)),
        "minimax_m3" => Box::new(minimax_m3::MinimaxM3Parser::new(
            stops,
            thinking,
            prompt_opens,
        )),
        "ministral3" => Box::new(ministral3::Ministral3Parser::new(
            stops,
            thinking,
            prompt_opens,
        )),
        "muse" => Box::new(muse::MuseParser::new(stops, thinking, prompt_opens)),
        "olala" => Box::new(olala::OlalaParser::new(stops, thinking, prompt_opens)),
        "qwen3_coder" => Box::new(qwen3_coder::Qwen3CoderParser::new(
            stops,
            thinking,
            prompt_opens,
        )),
        "translate_gemma" => Box::new(translate_gemma::TranslateGemmaParser::new(
            stops,
            thinking,
            prompt_opens,
        )),
        "qwen35" | "qwen4exp" | "dory2" => {
            Box::new(qwen35::Qwen35Parser::new(stops, thinking, prompt_opens))
        }
        "lfm3" => Box::new(lfm3::Lfm3Parser::new(stops, thinking, prompt_opens)),
        _ => Box::new(tags::TagParser::new(
            tags::ParseConfig::chatml(thinking, prompt_opens),
            stops,
        )),
    }
}

/// Raw text parser with no reasoning or tool-call framing.
pub fn plain(stops: Vec<String>) -> Box<dyn ResponseParser> {
    Box::new(tags::TagParser::new(tags::ParseConfig::plain(), stops))
}

/// Whether a rendered generation prompt already leaves a thinking block open.
pub fn prompt_opens_thinking(prompt: &str) -> bool {
    prompt.trim_end().ends_with(tags::THINK_OPEN)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_prefilled_thinking_prompt() {
        let open = tags::THINK_OPEN;
        let close = tags::THINK_CLOSE;
        assert!(prompt_opens_thinking(&format!(
            "<|im_start|>assistant\n{open}\n"
        )));
        assert!(prompt_opens_thinking(&format!(
            "<|im_start|>assistant\n{open}"
        )));
        assert!(!prompt_opens_thinking(&format!(
            "<|im_start|>assistant\n{open}\n\n{close}\n\n"
        )));
        assert!(!prompt_opens_thinking("<|im_start|>assistant\n"));
    }
}
