"""Benchmark schema compilation, cold mask computation, and cached state hits."""

from __future__ import annotations

import time

from dfa_logit_mask import (
    HAS_RUST_CORE,
    JsonSchemaDfaCompiler,
    LogitMasker,
    VocabIndex,
)


def build_synthetic_bpe_vocab(vocab_size: int = 8192) -> VocabIndex:
    vocab = VocabIndex(vocab_size)
    seed_tokens = [
        b"{",
        b"}",
        b":",
        b",",
        b'"',
        b'"status"',
        b'"amount"',
        b'"currency"',
        b'"approved"',
        b'"rejected"',
        b"true",
        b"false",
        b"null",
    ]
    for tid, tok in enumerate(seed_tokens):
        vocab.insert(tid, tok)

    for tid in range(len(seed_tokens), vocab_size):
        if tid % 3 == 0:
            vocab.insert(tid, f"_{tid}".encode("ascii"))
        elif tid % 3 == 1:
            vocab.insert(tid, f"{tid % 1000}".encode("ascii"))
        else:
            vocab.insert(tid, f"tok{tid:05d}".encode("ascii"))
    return vocab


def main() -> None:
    schema = {
        "status": ["approved", "rejected", "pending"],
        "amount": "number",
        "currency": "string",
        "valid": "boolean",
    }

    t0 = time.perf_counter()
    dfa, _ = JsonSchemaDfaCompiler.compile_simple_kv(schema)
    compile_ms = (time.perf_counter() - t0) * 1000.0

    vocab = build_synthetic_bpe_vocab(8192)
    masker = LogitMasker(dfa, vocab)

    t1 = time.perf_counter()
    allowed_cold = masker.get_allowed_tokens(0)
    cold_ms = (time.perf_counter() - t1) * 1000.0

    t2 = time.perf_counter()
    for _ in range(100):
        masker.get_allowed_tokens(0)
    warm_ms = ((time.perf_counter() - t2) * 1000.0) / 100.0

    backend = "rust-pyo3" if HAS_RUST_CORE else "python-fallback"
    print(f"Backend: {backend} | Vocab: 8192 | Allowed@0: {len(allowed_cold)}")
    print(f"Compile: {compile_ms:.3f} ms | Cold mask: {cold_ms:.3f} ms | Warm hit: {warm_ms:.4f} ms")


if __name__ == "__main__":
    main()
