//! The tokens the live device state already holds.
//!
//! A chat turn re-sends the whole conversation, so the next request's prompt is
//! almost always an extension of what is still resident in VRAM: the previous
//! prompt, the reply, and the new message. Stepping only the new tail is what
//! makes a warm turn cost its own tokens instead of the whole prompt. The
//! prefix cache cannot do this on its own — it restores the last 256-token grid
//! boundary and redoes everything after it, and it is off unless a directory is
//! configured.
//!
//! The list is the runner's own record of what it fed the model, kept beside
//! the KV and recurrent state rather than derived from them: a hybrid layer's
//! recurrent state is a function of the whole sequence, so there is nothing in
//! it to read a token count back out of.

/// The stepped-token list a runner keeps beside its KV and recurrent state.
#[derive(Default, Clone)]
pub struct Stepped {
    tokens: Vec<u32>,
}

/// How much of `ids` a state holding `held` already covers, or 0 when it has to
/// be rebuilt. Recurrent state cannot be rewound, so a prompt that is not a
/// strict extension of the last one is a miss even when it shares a prefix.
pub fn continue_len(held: &[u32], ids: &[u32]) -> usize {
    let n = held.len();
    if n == 0 || n > ids.len() || ids[..n] != held[..] {
        if n > 0 && !ids.is_empty() {
            let common = held.iter().zip(ids).take_while(|(a, b)| a == b).count();
            tracing::debug!(
                held = n,
                ids = ids.len(),
                common,
                "state is not a prefix of the prompt"
            );
        }
        return 0;
    }
    n
}

impl Stepped {
    /// How much of `ids` the state already holds, or 0 when it has to be
    /// rebuilt.
    pub fn continue_len(&self, ids: &[u32]) -> usize {
        continue_len(&self.tokens, ids)
    }

    /// Record tokens the state holds now.
    pub fn record(&mut self, tokens: &[u32]) {
        self.tokens.extend_from_slice(tokens);
    }

    /// Declare the tokens the state holds as of now, replacing what was known.
    pub fn set(&mut self, tokens: &[u32]) {
        self.tokens.clear();
        self.tokens.extend_from_slice(tokens);
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// The tokens the state holds, oldest first.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// A freshly reset state holds nothing.
    pub fn clear(&mut self) {
        self.tokens.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_strict_extension_continues() {
        let mut s = Stepped::default();
        assert_eq!(s.continue_len(&[1, 2, 3]), 0, "empty state holds nothing");
        s.record(&[1, 2, 3]);
        assert_eq!(
            s.continue_len(&[1, 2, 3]),
            3,
            "the same prompt is a full hit"
        );
        assert_eq!(s.continue_len(&[1, 2, 3, 4]), 3, "a longer prompt extends");
        assert_eq!(s.continue_len(&[1, 2]), 0, "a shorter prompt cannot rewind");
        assert_eq!(
            s.continue_len(&[1, 2, 9, 4]),
            0,
            "a diverging prefix is a miss"
        );
        assert_eq!(s.continue_len(&[9]), 0);
    }

    #[test]
    fn recording_appends_and_clearing_forgets() {
        let mut s = Stepped::default();
        s.record(&[1, 2]);
        s.record(&[3]);
        assert_eq!(s.len(), 3);
        assert_eq!(s.continue_len(&[1, 2, 3, 4]), 3);
        s.clear();
        assert!(s.is_empty());
        assert_eq!(s.continue_len(&[1, 2, 3, 4]), 0);
    }
}
