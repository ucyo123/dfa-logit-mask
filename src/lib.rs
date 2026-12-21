pub mod bitmask;
pub mod dfa;
pub mod trie;

use std::collections::HashMap;
use std::sync::Mutex;

use bitmask::{BitmaskBuffer, MaskGenerator};
use dfa::DfaEngine;
use pyo3::prelude::*;
use trie::VocabIndex;

#[pyclass(name = "DfaEngine")]
pub struct PyDfaEngine {
    pub inner: DfaEngine,
}

#[pymethods]
impl PyDfaEngine {
    #[new]
    #[pyo3(signature = (num_states, start_state=0))]
    pub fn new(num_states: usize, start_state: u32) -> Self {
        Self {
            inner: DfaEngine::new(num_states, start_state),
        }
    }

    pub fn set_transition(&mut self, from_state: u32, byte: u8, to_state: u32) {
        self.inner.set_transition(from_state, byte, to_state);
    }

    pub fn set_transitions_for_range(&mut self, from_state: u32, start_b: u8, end_b: u8, to_state: u32) {
        self.inner.set_transitions_for_range(from_state, start_b, end_b, to_state);
    }

    pub fn set_accepting(&mut self, state: u32, is_accepting: bool) {
        self.inner.set_accepting(state, is_accepting);
    }

    pub fn next_state(&self, state: u32, byte: u8) -> u32 {
        self.inner.next_state(state, byte)
    }

    pub fn is_accepting(&self, state: u32) -> bool {
        self.inner.is_accepting(state)
    }

    pub fn walk_bytes(&self, state: u32, bytes: &[u8]) -> Option<u32> {
        self.inner.walk_bytes(state, bytes)
    }
}

#[pyclass(name = "VocabIndex")]
pub struct PyVocabIndex {
    pub inner: VocabIndex,
}

#[pymethods]
impl PyVocabIndex {
    #[new]
    pub fn new(vocab_size: usize) -> Self {
        Self {
            inner: VocabIndex::new(vocab_size),
        }
    }

    pub fn insert(&mut self, token_id: i64, bytes: &[u8]) {
        if let Ok(tid) = u32::try_from(token_id) {
            self.inner.insert(tid, bytes);
        }
    }
}

#[pyclass(name = "LogitMasker")]
pub struct PyLogitMasker {
    dfa: DfaEngine,
    vocab: VocabIndex,
    mask_cache: Mutex<HashMap<u32, BitmaskBuffer>>,
}

impl PyLogitMasker {
    fn get_or_compute_mask(&self, current_state: u32) -> BitmaskBuffer {
        if let Ok(cache) = self.mask_cache.lock() {
            if let Some(cached) = cache.get(&current_state) {
                return cached.clone();
            }
        }
        let computed = MaskGenerator::compute_mask(&self.dfa, &self.vocab, current_state);
        if let Ok(mut cache) = self.mask_cache.lock() {
            cache.insert(current_state, computed.clone());
        }
        computed
    }
}

#[pymethods]
impl PyLogitMasker {
    #[new]
    pub fn new(dfa: &PyDfaEngine, vocab: &PyVocabIndex) -> Self {
        Self {
            dfa: dfa.inner.clone(),
            vocab: VocabIndex {
                nodes: vocab.inner.nodes.clone(),
                token_bytes: vocab.inner.token_bytes.clone(),
                vocab_size: vocab.inner.vocab_size,
            },
            mask_cache: Mutex::new(HashMap::new()),
        }
    }

    /// Returns list of valid next token IDs given current DFA state.
    pub fn get_allowed_tokens(&self, current_state: u32) -> Vec<u32> {
        self.get_or_compute_mask(current_state).allowed_token_ids()
    }

    /// Returns the packed 64-bit bitmask words for the given DFA state.
    pub fn mask_words(&self, current_state: u32) -> Vec<u64> {
        self.get_or_compute_mask(current_state).words
    }

    /// Advances DFA state by token ID. Returns new state, or u32::MAX if invalid.
    pub fn advance(&self, current_state: u32, token_id: u32) -> u32 {
        if let Some(bytes) = self.vocab.get_token_bytes(token_id) {
            self.dfa.walk_bytes(current_state, bytes).unwrap_or(dfa::DEAD_STATE)
        } else {
            dfa::DEAD_STATE
        }
    }

    /// In-place applies -infinity mask to invalid token logits.
    pub fn apply_mask(&self, mut logits: Vec<f32>, current_state: u32) -> Vec<f32> {
        let mask = self.get_or_compute_mask(current_state);
        MaskGenerator::apply_mask_to_logits(&mut logits, &mask);
        logits
    }

    pub fn clear_cache(&self) {
        if let Ok(mut cache) = self.mask_cache.lock() {
            cache.clear();
        }
    }

    pub fn cache_size(&self) -> usize {
        self.mask_cache.lock().map(|c| c.len()).unwrap_or(0)
    }

    pub fn is_accepting_state(&self, state: u32) -> bool {
        self.dfa.is_accepting(state)
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDfaEngine>()?;
    m.add_class::<PyVocabIndex>()?;
    m.add_class::<PyLogitMasker>()?;
    m.add("__version__", "0.1.0")?;
    Ok(())
}
