"""Minimal Pydantic -> DFA logit-masking walkthrough (runs with or without Rust _core)."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel

from dfa_logit_mask import (
    DfaLogitsProcessor,
    HAS_RUST_CORE,
    JsonSchemaDfaCompiler,
    LogitMasker,
    VocabIndex,
)


class Action(str, Enum):
    BUY = "buy"
    SELL = "sell"


class Decision(BaseModel):
    action: Action
    qty: int
    limit_price: Optional[float]


def main() -> None:
    dfa, final_state = JsonSchemaDfaCompiler.compile_pydantic(Decision)

    vocab = VocabIndex(6)
    tokens = [b"{", b'"action":"buy"', b',"qty":10', b',"limit_price":null}', b"oops", b""]
    for tid, raw in enumerate(tokens):
        vocab.insert(tid, raw)

    # token 5 reserved for <eos>
    masker = LogitMasker(dfa, vocab)
    proc = DfaLogitsProcessor(masker, initial_state=0, eos_token_id=5)

    backend = "rust-pyo3" if HAS_RUST_CORE else "python-fallback"
    print(f"Backend: {backend}")

    for step_tid in (0, 1, 2, 3):
        allowed = masker.get_allowed_tokens(proc.current_state)
        masked = proc(None, [0.1, 0.2, 0.3, 0.4, 9.9, 1.5])
        print(
            f"state={proc.current_state} allowed={allowed} "
            f"eos_logit={masked[5]} -> step tid={step_tid} ({tokens[step_tid]!r})"
        )
        proc.step(step_tid)

    assert proc.current_state == final_state
    final_masked = proc(None, [0.1, 0.2, 0.3, 0.4, 9.9, 1.5])
    print(f"final state={proc.current_state} (accepting) eos_logit={final_masked[5]}")


if __name__ == "__main__":
    main()
