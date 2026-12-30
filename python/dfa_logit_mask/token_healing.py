"""Prefix token-healing helper for prompts ending mid-JSON token."""

from __future__ import annotations

from typing import Any, List, Sequence, Tuple


def _state_prefixes(dfa: Any, start_state: int, prefix_bytes: bytes) -> List[int]:
    """Return DFA states at every byte offset 0..len(prefix_bytes), stopping on dead state."""
    states = [start_state]
    curr = start_state
    for b in prefix_bytes:
        nxt = dfa.walk_bytes(curr, bytes([b]))
        if nxt is None:
            break
        curr = nxt
        states.append(curr)
    return states


def find_boundary_continuations(
    vocab_tokens: Sequence[bytes],
    prefix_bytes: bytes,
    dfa: Any,
    start_state: int = 0,
    *,
    max_rewind_bytes: int = 16,
) -> List[Tuple[int, int]]:
    """Find vocab tokens that straddle the end of ``prefix_bytes`` and stay DFA-valid.

    Returns ``(token_id, next_state)`` pairs for tokens whose prefix matches a
    non-empty suffix of ``prefix_bytes`` (up to ``max_rewind_bytes``) and that
    extend at least one byte past the boundary without hitting a dead state.
    """
    if max_rewind_bytes < 1:
        raise ValueError(f"max_rewind_bytes must be >= 1, got {max_rewind_bytes}")
    if not prefix_bytes:
        return []

    states = _state_prefixes(dfa, start_state, prefix_bytes)
    if len(states) != len(prefix_bytes) + 1:
        raise ValueError("prefix_bytes is not accepted as a valid DFA prefix")

    prefix_len = len(prefix_bytes)
    max_k = min(prefix_len, max_rewind_bytes)
    results: List[Tuple[int, int]] = []

    for tid, tok in enumerate(vocab_tokens):
        if not tok:
            continue
        tok_len = len(tok)
        matched_state = None
        for k in range(min(max_k, tok_len - 1), 0, -1):
            if prefix_bytes[prefix_len - k :] == tok[:k]:
                nxt = dfa.walk_bytes(states[prefix_len - k], tok)
                if nxt is not None:
                    matched_state = nxt
                    break
        if matched_state is not None:
            results.append((tid, matched_state))

    return results


def compute_healed_prefix_tokens(
    vocab_tokens: Sequence[bytes],
    prefix_bytes: bytes,
    dfa: Any,
    start_state: int = 0,
    *,
    max_rewind_bytes: int = 16,
) -> List[int]:
    """Return token IDs that validly heal and advance past ``prefix_bytes``."""
    return [
        tid
        for tid, _ in find_boundary_continuations(
            vocab_tokens,
            prefix_bytes,
            dfa,
            start_state=start_state,
            max_rewind_bytes=max_rewind_bytes,
        )
    ]
