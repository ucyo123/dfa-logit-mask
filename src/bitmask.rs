//! 64-bit packed chunked bitmask generation and logit filtering.

use crate::dfa::{DfaEngine, DEAD_STATE};
use crate::trie::VocabIndex;

#[derive(Clone, Debug)]
pub struct BitmaskBuffer {
    pub words: Vec<u64>,
    pub vocab_size: usize,
}

impl BitmaskBuffer {
    pub fn new(vocab_size: usize) -> Self {
        let num_words = (vocab_size + 63) / 64;
        Self {
            words: vec![0u64; num_words],
            vocab_size,
        }
    }

    #[inline]
    pub fn set_allowed(&mut self, token_id: u32) {
        let idx = (token_id as usize) / 64;
        let bit = (token_id as usize) % 64;
        if idx < self.words.len() {
            self.words[idx] |= 1u64 << bit;
        }
    }

    #[inline]
    pub fn is_allowed(&self, token_id: u32) -> bool {
        let idx = (token_id as usize) / 64;
        let bit = (token_id as usize) % 64;
        if idx < self.words.len() {
            (self.words[idx] & (1u64 << bit)) != 0
        } else {
            false
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.words.fill(0);
    }

    /// Extracts all allowed token IDs using `trailing_zeros` bit-scanning in O(popcnt).
    pub fn allowed_token_ids(&self) -> Vec<u32> {
        let mut out = Vec::new();
        for (w_idx, &raw_word) in self.words.iter().enumerate() {
            let mut word = raw_word;
            let base = w_idx * 64;
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                let tid = base + bit;
                if tid < self.vocab_size {
                    out.push(tid as u32);
                }
                word &= word - 1;
            }
        }
        out
    }
}

pub struct MaskGenerator;

impl MaskGenerator {
    /// Computes the allowed token bitmask for a given DFA state via prefix-trie DFS,
    /// pruning dead subtrees at shared token prefixes.
    pub fn compute_mask(dfa: &DfaEngine, vocab: &VocabIndex, current_state: u32) -> BitmaskBuffer {
        let mut buffer = BitmaskBuffer::new(vocab.vocab_size);
        if current_state == DEAD_STATE || vocab.nodes.is_empty() {
            return buffer;
        }

        let mut stack: Vec<(usize, u32)> = Vec::with_capacity(256);

        // Start from depth 1 so empty tokens registered at root (nodes[0]) are excluded.
        for (byte, &child_idx) in vocab.nodes[0].children.iter().enumerate() {
            if child_idx != u32::MAX {
                let next_dfa = dfa.next_state(current_state, byte as u8);
                if next_dfa != DEAD_STATE {
                    stack.push((child_idx as usize, next_dfa));
                }
            }
        }

        while let Some((node_idx, dfa_state)) = stack.pop() {
            let node = &vocab.nodes[node_idx];
            for &token_id in &node.token_ids {
                buffer.set_allowed(token_id);
            }
            for (byte, &child_idx) in node.children.iter().enumerate() {
                if child_idx != u32::MAX {
                    let next_dfa = dfa.next_state(dfa_state, byte as u8);
                    if next_dfa != DEAD_STATE {
                        stack.push((child_idx as usize, next_dfa));
                    }
                }
            }
        }

        buffer
    }

    /// In-place applies the bitmask to a slice of float logits:
    /// Disallowed tokens are set to -infinity.
    pub fn apply_mask_to_logits(logits: &mut [f32], mask: &BitmaskBuffer) {
        let n = logits.len().min(mask.vocab_size);
        let num_words = n / 64;

        for w_idx in 0..num_words {
            let word = mask.words[w_idx];
            let base_offset = w_idx * 64;

            if word == 0 {
                // All 64 tokens are invalid
                for i in 0..64 {
                    logits[base_offset + i] = f32::NEG_INFINITY;
                }
            } else if word == u64::MAX {
                // All 64 tokens are valid; no modification needed
                continue;
            } else {
                for bit in 0..64 {
                    if (word & (1u64 << bit)) == 0 {
                        logits[base_offset + bit] = f32::NEG_INFINITY;
                    }
                }
            }
        }

        // Remaining boundary elements
        let remainder_start = num_words * 64;
        for i in remainder_start..n {
            if !mask.is_allowed(i as u32) {
                logits[i] = f32::NEG_INFINITY;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mask_application() {
        let mut mask = BitmaskBuffer::new(4);
        mask.set_allowed(1);
        mask.set_allowed(2);

        let mut logits = vec![0.5f32, 1.2f32, -0.3f32, 2.0f32];
        MaskGenerator::apply_mask_to_logits(&mut logits, &mask);

        assert_eq!(logits[0], f32::NEG_INFINITY);
        assert_eq!(logits[1], 1.2f32);
        assert_eq!(logits[2], -0.3f32);
        assert_eq!(logits[3], f32::NEG_INFINITY);
    }

    #[test]
    fn test_trie_dfs_prunes_shared_prefixes_and_skips_empty_tokens() {
        let mut dfa = DfaEngine::new(6, 0);
        dfa.set_transition(0, b't', 1);
        dfa.set_transition(1, b'r', 2);
        dfa.set_transition(2, b'u', 3);
        dfa.set_transition(3, b'e', 4);
        dfa.set_accepting(4, true);

        let mut vocab = VocabIndex::new(5);
        vocab.insert(0, b"");
        vocab.insert(1, b"tr");
        vocab.insert(2, b"true");
        vocab.insert(3, b"try");
        vocab.insert(4, b"false");

        let mask = MaskGenerator::compute_mask(&dfa, &vocab, 0);
        assert!(!mask.is_allowed(0));
        assert!(mask.is_allowed(1));
        assert!(mask.is_allowed(2));
        assert!(!mask.is_allowed(3));
        assert!(!mask.is_allowed(4));
        assert_eq!(mask.allowed_token_ids(), vec![1, 2]);
    }
}
