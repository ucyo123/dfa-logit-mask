# Changelog

## Unreleased

- `compile_json_schema` and `compile_pydantic` adapters supporting `Enum`, `$ref`/`$defs`, and `Optional` (`anyOf`).
- `DEAD_STATE` EOS fallback (`allow_eos_on_dead_state=True`) to avoid all-`-inf` softmax NaNs, plus `prompt_length` auto-sync from `input_ids`.
- `VocabIndex::insert` deduplication when overwriting an existing token slot and negative-ID guard in the Python fallback.
- `trailing_zeros()` bit-scanning for `get_allowed_tokens` and `mask_words()` exposure.
- Scientific notation (`e`/`E`) in JSON `number` values, `\uXXXX` unicode escapes, safe `json.dumps` key/enum escaping, and collision-free prefix-trie literal insertion.
- Decoupled `extension-module` feature in `Cargo.toml` so `cargo test --lib` links cleanly.

## 0.1.0

- Byte-level DFA engine, vocab prefix trie, and 64-bit packed bitmask generator (Rust/PyO3 + Python fallback).
- Flat JSON KV compiler with RFC-3629 UTF-8 multi-byte transitions, EOS gating, per-sequence batch state tracking, and per-state mask caching.
