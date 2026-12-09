"""
JSON Schema to Deterministic Finite Automaton (DFA) state compiler.
Compiles typed JSON specifications into byte-level transition tables.
"""

from __future__ import annotations

from typing import Dict, List, Tuple
from dfa_logit_mask import DfaEngine


class _DfaBuilder:
    """Two-pass DFA graph builder with monotonic state allocation."""

    def __init__(self) -> None:
        self._num_states = 1  # state 0 is always start_state
        self._edges: List[Tuple[int, int, int, int]] = []  # (from, start_b, end_b, to)
        self._accepting: List[int] = []

    def new_state(self) -> int:
        state_id = self._num_states
        self._num_states += 1
        return state_id

    def add_byte(self, from_s: int, to_s: int, byte: int) -> None:
        self._edges.append((from_s, byte, byte, to_s))

    def add_range(self, from_s: int, to_s: int, start_b: int, end_b: int) -> None:
        self._edges.append((from_s, start_b, end_b, to_s))

    def add_literal(self, from_s: int, to_s: int, text: str) -> None:
        bytes_data = text.encode("utf-8")
        if not bytes_data:
            return
        curr = from_s
        for b in bytes_data[:-1]:
            nxt = self.new_state()
            self.add_byte(curr, nxt, b)
            curr = nxt
        self.add_byte(curr, to_s, bytes_data[-1])

    def set_accepting(self, state: int) -> None:
        self._accepting.append(state)

    def build(self, start_state: int = 0) -> DfaEngine:
        dfa = DfaEngine(self._num_states, start_state=start_state)
        for from_s, start_b, end_b, to_s in self._edges:
            if start_b == end_b:
                dfa.set_transition(from_s, start_b, to_s)
            else:
                dfa.set_transitions_for_range(from_s, start_b, end_b, to_s)
        for acc in self._accepting:
            dfa.set_accepting(acc, True)
        return dfa


class JsonSchemaDfaCompiler:
    """
    Compiles structured JSON schemas into byte-level DFA state transition tables.
    Guarantees that token decoding stays strictly within the schema's grammar.
    """

    @classmethod
    def compile_simple_kv(
        cls,
        schema: Dict[str, str],
    ) -> Tuple[DfaEngine, int]:
        """
        Compiles a flat JSON object schema:
        e.g. {"name": "string", "age": "integer", "active": "boolean"}
        """
        builder = _DfaBuilder()
        curr_state = 0

        # Expect '{'
        s_after_open = builder.new_state()
        builder.add_byte(curr_state, s_after_open, ord("{"))
        curr_state = s_after_open

        for f_idx, (field_name, field_type) in enumerate(schema.items()):
            if f_idx > 0:
                s_comma = builder.new_state()
                builder.add_byte(curr_state, s_comma, ord(","))
                curr_state = s_comma

            # Match field key: "field_name":
            s_key = builder.new_state()
            builder.add_literal(curr_state, s_key, f'"{field_name}":')
            curr_state = s_key

            if field_type == "string":
                s_quote1 = builder.new_state()
                builder.add_byte(curr_state, s_quote1, ord('"'))

                s_str_body = builder.new_state()
                for src in (s_quote1, s_str_body):
                    builder.add_range(src, s_str_body, ord("a"), ord("z"))
                    builder.add_range(src, s_str_body, ord("A"), ord("Z"))
                    builder.add_range(src, s_str_body, ord("0"), ord("9"))
                    builder.add_byte(src, s_str_body, ord(" "))
                    builder.add_byte(src, s_str_body, ord("_"))

                s_quote2 = builder.new_state()
                builder.add_byte(s_str_body, s_quote2, ord('"'))
                builder.add_byte(s_quote1, s_quote2, ord('"'))  # empty string allowed
                curr_state = s_quote2

            elif field_type == "integer":
                s_digits = builder.new_state()
                builder.add_range(curr_state, s_digits, ord("0"), ord("9"))
                builder.add_range(s_digits, s_digits, ord("0"), ord("9"))
                curr_state = s_digits

            elif field_type == "boolean":
                s_bool_end = builder.new_state()
                builder.add_literal(curr_state, s_bool_end, "true")
                builder.add_literal(curr_state, s_bool_end, "false")
                curr_state = s_bool_end

            else:
                raise ValueError(f"Unsupported field type: {field_type!r}")

        s_final = builder.new_state()
        builder.add_byte(curr_state, s_final, ord("}"))
        builder.set_accepting(s_final)

        return builder.build(start_state=0), s_final
