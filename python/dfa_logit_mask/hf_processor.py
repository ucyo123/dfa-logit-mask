"""
HuggingFace & PyTorch compatible LogitsProcessor for constrained decoding.
"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence
from dfa_logit_mask import LogitMasker

DEAD_STATE = 0xFFFFFFFF


class DfaLogitsProcessor:
    """
    Constrains next-token sampling to only tokens that satisfy the DFA state machine.
    Supports per-sequence batch state tracking, input_ids auto-sync, and EOS gating.
    """

    def __init__(
        self,
        masker: LogitMasker,
        initial_state: int = 0,
        eos_token_id: Optional[int] = None,
        prompt_length: Optional[int] = None,
        allow_eos_on_dead_state: bool = True,
    ):
        self.masker = masker
        self.initial_state = initial_state
        self.eos_token_id = eos_token_id
        self.prompt_length = prompt_length
        self.allow_eos_on_dead_state = allow_eos_on_dead_state
        self.batch_states: List[int] = [initial_state]
        self._synced_lengths: List[int] = [prompt_length or 0]
        self.history_tokens: List[int] = []

    @property
    def current_state(self) -> int:
        return self.batch_states[0]

    @current_state.setter
    def current_state(self, value: int) -> None:
        self.batch_states[0] = value

    def _mask_row(self, row_scores: List[float], state: int) -> List[float]:
        masked = list(self.masker.apply_mask(row_scores, state))
        if self.eos_token_id is not None and 0 <= self.eos_token_id < len(masked):
            allow_eos = self.masker.is_accepting_state(state) or (
                state == DEAD_STATE and self.allow_eos_on_dead_state
            )
            if allow_eos:
                masked[self.eos_token_id] = row_scores[self.eos_token_id]
            else:
                masked[self.eos_token_id] = float("-inf")
        return masked

    def _ensure_batch_size(self, batch_size: int) -> None:
        while len(self.batch_states) < batch_size:
            self.batch_states.append(self.initial_state)
            self._synced_lengths.append(self.prompt_length or 0)

    def _sync_from_input_ids(self, input_ids: Any) -> None:
        if input_ids is None or self.prompt_length is None:
            return
        rows = input_ids.tolist() if hasattr(input_ids, "tolist") else input_ids
        if not isinstance(rows, list) or not rows:
            return
        if not isinstance(rows[0], list):
            rows = [rows]
        self._ensure_batch_size(len(rows))
        for b, seq in enumerate(rows):
            start_idx = self._synced_lengths[b]
            if len(seq) > start_idx:
                for tid in seq[start_idx:]:
                    self.batch_states[b] = self.masker.advance(self.batch_states[b], int(tid))
                    if b == 0:
                        self.history_tokens.append(int(tid))
                self._synced_lengths[b] = len(seq)

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        """
        PyTorch / HuggingFace compatible call signature:
        scores: FloatTensor of shape (batch_size, vocab_size) or Python 1D/2D list.
        """
        self._sync_from_input_ids(input_ids)

        if hasattr(scores, "clone") and hasattr(scores, "tolist"):
            batch_size = scores.shape[0]
            self._ensure_batch_size(batch_size)
            for b in range(batch_size):
                row_scores = scores[b].tolist()
                masked_row = self._mask_row(row_scores, self.batch_states[b])
                if hasattr(scores, "new_tensor"):
                    scores[b] = scores.new_tensor(masked_row)
                else:
                    for tid, val in enumerate(masked_row):
                        if math.isinf(val) and val < 0:
                            scores[b][tid] = float("-inf")
            return scores

        if isinstance(scores, list):
            if scores and isinstance(scores[0], list):
                self._ensure_batch_size(len(scores))
                return [
                    self._mask_row(row, self.batch_states[b])
                    for b, row in enumerate(scores)
                ]
            return self._mask_row(scores, self.batch_states[0])

        return scores

    def step(self, token_id: int, batch_idx: int = 0) -> int:
        """Advances DFA state for a single batch sequence."""
        self._ensure_batch_size(batch_idx + 1)
        if batch_idx == 0:
            self.history_tokens.append(token_id)
        self.batch_states[batch_idx] = self.masker.advance(self.batch_states[batch_idx], token_id)
        self._synced_lengths[batch_idx] += 1
        return self.batch_states[batch_idx]

    def step_batch(self, token_ids: Sequence[int]) -> List[int]:
        """Advances DFA states across all sequences in the batch."""
        self._ensure_batch_size(len(token_ids))
        for b, tid in enumerate(token_ids):
            self.batch_states[b] = self.masker.advance(self.batch_states[b], tid)
            self._synced_lengths[b] += 1
        return list(self.batch_states)

    def reset(self, batch_size: int = 1, prompt_length: Optional[int] = None) -> None:
        if prompt_length is not None:
            self.prompt_length = prompt_length
        n = max(1, batch_size)
        self.batch_states = [self.initial_state] * n
        self._synced_lengths = [self.prompt_length or 0] * n
        self.history_tokens.clear()
