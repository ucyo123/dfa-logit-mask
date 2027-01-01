"""
JSON Schema to Deterministic Finite Automaton (DFA) state compiler.
Compiles typed JSON specifications into byte-level transition tables.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union
from dfa_logit_mask import DfaEngine

SchemaFieldSpec = Union[str, Sequence[str], Dict[str, Any]]
_JSON_WHITESPACE = (ord(" "), ord("\t"), ord("\n"), ord("\r"))
_MAX_BOUNDED_ARRAY_ITEMS = 16
_UNSUPPORTED_CONSTRAINT_KEYWORDS = (
    "pattern",
    "minLength",
    "maxLength",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "uniqueItems",
    "contains",
    "prefixItems",
    "oneOf",
    "allOf",
    "not",
    "patternProperties",
    "if",
    "then",
    "else",
    "format",
)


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

    def add_whitespace_loop(self, state: int) -> None:
        for ws in _JSON_WHITESPACE:
            self.add_byte(state, state, ws)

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

    def add_literals_trie(self, from_s: int, texts: Iterable[str]) -> List[int]:
        """Compiles multiple literal alternatives via a shared prefix trie without edge collisions."""
        encoded = sorted({t.encode("utf-8") for t in texts if t})
        if not encoded:
            raise ValueError("Literal alternative set cannot be empty")

        trie_nodes: Dict[Tuple[int, int], int] = {}
        terminals: List[int] = []
        for seq in encoded:
            curr = from_s
            for b in seq:
                key = (curr, b)
                nxt = trie_nodes.get(key)
                if nxt is None:
                    nxt = self.new_state()
                    self.add_byte(curr, nxt, b)
                    trie_nodes[key] = nxt
                curr = nxt
            if curr not in terminals:
                terminals.append(curr)
        return terminals

    def set_accepting(self, state: int) -> None:
        self._accepting.append(state)

    def build(
        self,
        start_state: int = 0,
        *,
        max_states: Optional[int] = None,
    ) -> DfaEngine:
        if max_states is not None:
            if max_states < 1:
                raise ValueError(f"max_states must be >= 1, got {max_states}")
            if self._num_states > max_states:
                raise ValueError(
                    f"Compiled DFA requires {self._num_states} states, exceeding max_states={max_states}"
                )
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
    def _compile_object(
        cls,
        builder: _DfaBuilder,
        entry_s: int,
        schema: Dict[str, SchemaFieldSpec],
    ) -> int:
        if not schema:
            raise ValueError("Schema must contain at least one field")

        s_after_open = builder.new_state()
        builder.add_byte(entry_s, s_after_open, ord("{"))
        builder.add_whitespace_loop(s_after_open)

        curr_entries: List[int] = [s_after_open]

        for f_idx, (field_name, field_spec) in enumerate(schema.items()):
            if f_idx > 0:
                s_comma = builder.new_state()
                builder.add_whitespace_loop(s_comma)
                for src in curr_entries:
                    builder.add_byte(src, s_comma, ord(","))
                curr_entries = [s_comma]

            # curr_entries always holds a single whitespace-looping state here
            s_key_start = curr_entries[0]

            s_before_colon = builder.new_state()
            builder.add_whitespace_loop(s_before_colon)
            builder.add_literal(s_key_start, s_before_colon, json.dumps(field_name, ensure_ascii=False))

            s_after_colon = builder.new_state()
            builder.add_byte(s_before_colon, s_after_colon, ord(":"))
            builder.add_whitespace_loop(s_after_colon)

            curr_entries = cls._compile_value(builder, s_after_colon, field_spec)

            # Allow optional trailing whitespace after any value exit state
            s_post_val = builder.new_state()
            builder.add_whitespace_loop(s_post_val)
            for exit_s in list(curr_entries):
                for ws in _JSON_WHITESPACE:
                    builder.add_byte(exit_s, s_post_val, ws)
            curr_entries = list(curr_entries) + [s_post_val]

        s_final = builder.new_state()
        for src in curr_entries:
            builder.add_byte(src, s_final, ord("}"))
        return s_final

    @classmethod
    def compile_simple_kv(
        cls,
        schema: Dict[str, SchemaFieldSpec],
        *,
        max_states: Optional[int] = None,
    ) -> Tuple[DfaEngine, int]:
        """
        Compiles a flat or nested JSON object schema supporting string, integer,
        number, boolean, null, enum lists, bounded arrays, and nested objects.
        """
        builder = _DfaBuilder()
        s_final = cls._compile_object(builder, 0, schema)
        builder.set_accepting(s_final)
        return builder.build(start_state=0, max_states=max_states), s_final

    @classmethod
    def _check_strict_keywords(cls, node: Dict[str, Any]) -> None:
        present = [kw for kw in _UNSUPPORTED_CONSTRAINT_KEYWORDS if kw in node]
        if present:
            raise ValueError(
                f"Unsupported JSON Schema constraint keyword(s) in strict mode: {', '.join(present)}"
            )
        if "additionalProperties" in node and node["additionalProperties"] is not False:
            raise ValueError(
                "Unsupported 'additionalProperties' value in strict mode; only false or omitted is supported"
            )

    @classmethod
    def compile_json_schema(
        cls,
        json_schema: Dict[str, Any],
        *,
        strict: bool = True,
        max_depth: int = 4,
        max_states: Optional[int] = None,
    ) -> Tuple[DfaEngine, int]:
        """Compiles a standard JSON Schema dict (e.g. Pydantic model_json_schema)."""
        if max_depth < 0:
            raise ValueError(f"max_depth must be non-negative, got {max_depth}")
        if strict:
            cls._check_strict_keywords(json_schema)
        properties = json_schema.get("properties")
        if not isinstance(properties, dict) or not properties:
            raise ValueError("JSON Schema must define a non-empty 'properties' object")
        defs = json_schema.get("$defs", {})
        kv_spec: Dict[str, SchemaFieldSpec] = {
            name: cls._extract_field_spec(
                prop,
                defs,
                strict=strict,
                max_depth=max_depth,
                _depth=0,
                _ref_stack=frozenset(),
            )
            for name, prop in properties.items()
        }
        return cls.compile_simple_kv(kv_spec, max_states=max_states)

    @classmethod
    def compile_pydantic(
        cls,
        model_cls: Any,
        *,
        strict: bool = True,
        max_depth: int = 4,
        max_states: Optional[int] = None,
    ) -> Tuple[DfaEngine, int]:
        """Compiles a Pydantic BaseModel class into a deterministic byte-level DFA."""
        if hasattr(model_cls, "model_json_schema"):
            schema = model_cls.model_json_schema()
        elif hasattr(model_cls, "schema"):
            schema = model_cls.schema()
        else:
            raise TypeError(f"Expected a Pydantic model class, got {model_cls!r}")
        return cls.compile_json_schema(
            schema,
            strict=strict,
            max_depth=max_depth,
            max_states=max_states,
        )

    @classmethod
    def _extract_field_spec(
        cls,
        prop: Dict[str, Any],
        defs: Dict[str, Any],
        *,
        strict: bool = True,
        max_depth: int = 4,
        _depth: int = 0,
        _ref_stack: frozenset[str] = frozenset(),
    ) -> SchemaFieldSpec:
        if strict:
            cls._check_strict_keywords(prop)

        if "$ref" in prop:
            ref = prop["$ref"]
            if ref in _ref_stack:
                raise ValueError(f"Recursive JSON Schema $ref cycle detected: {ref!r}")
            prefix = "#/$defs/"
            if not ref.startswith(prefix):
                raise ValueError(f"Unsupported JSON Schema $ref: {ref!r}")
            target = defs.get(ref[len(prefix) :])
            if not isinstance(target, dict):
                raise ValueError(f"Unresolved JSON Schema $ref: {ref!r}")
            return cls._extract_field_spec(
                target,
                defs,
                strict=strict,
                max_depth=max_depth,
                _depth=_depth,
                _ref_stack=_ref_stack | {ref},
            )

        if "anyOf" in prop:
            return {
                "anyOf": [
                    cls._extract_field_spec(
                        sub,
                        defs,
                        strict=strict,
                        max_depth=max_depth,
                        _depth=_depth,
                        _ref_stack=_ref_stack,
                    )
                    for sub in prop["anyOf"]
                ]
            }

        if "enum" in prop:
            return [str(v) for v in prop["enum"]]

        prop_type = prop.get("type")
        if prop_type in ("string", "integer", "number", "boolean", "null"):
            return prop_type
        if prop_type == "object":
            if _depth >= max_depth:
                raise ValueError(f"Nested object depth exceeds max_depth={max_depth}")
            properties = prop.get("properties")
            if not isinstance(properties, dict) or not properties:
                raise ValueError(
                    f"Nested object property must define non-empty 'properties': {prop!r}"
                )
            return {
                "object": {
                    name: cls._extract_field_spec(
                        sub_prop,
                        defs,
                        strict=strict,
                        max_depth=max_depth,
                        _depth=_depth + 1,
                        _ref_stack=_ref_stack,
                    )
                    for name, sub_prop in properties.items()
                }
            }
        if prop_type == "array":
            items = prop.get("items")
            if not isinstance(items, dict):
                raise ValueError(f"Array property requires a typed 'items' schema: {prop!r}")
            min_items = prop.get("minItems", 0)
            max_items = prop.get("maxItems")
            if isinstance(min_items, bool) or not isinstance(min_items, int) or min_items < 0:
                raise ValueError(f"minItems must be a non-negative integer, got {min_items!r}")
            if max_items is None or isinstance(max_items, bool) or not isinstance(max_items, int):
                raise ValueError("Bounded arrays require an explicit integer 'maxItems'")
            if max_items < min_items:
                raise ValueError(f"maxItems ({max_items}) must be >= minItems ({min_items})")
            if max_items > _MAX_BOUNDED_ARRAY_ITEMS:
                raise ValueError(
                    f"maxItems ({max_items}) exceeds DFA cap ({_MAX_BOUNDED_ARRAY_ITEMS})"
                )
            return {
                "array": cls._extract_field_spec(
                    items,
                    defs,
                    strict=strict,
                    max_depth=max_depth,
                    _depth=_depth,
                    _ref_stack=_ref_stack,
                ),
                "minItems": min_items,
                "maxItems": max_items,
            }
        raise ValueError(f"Unsupported JSON Schema property: {prop!r}")

    @classmethod
    def _compile_value(
        cls,
        builder: _DfaBuilder,
        entry_s: int,
        field_spec: SchemaFieldSpec,
    ) -> List[int]:
        if isinstance(field_spec, dict) and "object" in field_spec:
            return [cls._compile_object(builder, entry_s, field_spec["object"])]
        if isinstance(field_spec, dict) and "anyOf" in field_spec:
            exits: List[int] = []
            for branch in field_spec["anyOf"]:
                exits.extend(cls._compile_value(builder, entry_s, branch))
            return exits
        if isinstance(field_spec, dict) and "array" in field_spec:
            item_spec = field_spec["array"]
            min_items = int(field_spec.get("minItems", 0))
            max_items = int(field_spec["maxItems"])
            if min_items < 0 or max_items < min_items or max_items > _MAX_BOUNDED_ARRAY_ITEMS:
                raise ValueError(
                    f"Invalid bounded array cardinality: minItems={min_items}, maxItems={max_items}"
                )

            s_open = builder.new_state()
            builder.add_byte(entry_s, s_open, ord("["))
            builder.add_whitespace_loop(s_open)

            s_close = builder.new_state()
            if min_items == 0:
                builder.add_byte(s_open, s_close, ord("]"))

            if max_items == 0:
                return [s_close]

            prev_exits: List[int] = []
            for idx in range(max_items):
                if idx == 0:
                    s_item_entry = s_open
                else:
                    s_comma = builder.new_state()
                    builder.add_whitespace_loop(s_comma)
                    for src in prev_exits:
                        builder.add_byte(src, s_comma, ord(","))
                    s_item_entry = s_comma

                raw_exits = cls._compile_value(builder, s_item_entry, item_spec)
                s_post_item = builder.new_state()
                builder.add_whitespace_loop(s_post_item)
                for exit_s in raw_exits:
                    for ws in _JSON_WHITESPACE:
                        builder.add_byte(exit_s, s_post_item, ws)
                prev_exits = list(raw_exits) + [s_post_item]

                if idx + 1 >= min_items:
                    for src in prev_exits:
                        builder.add_byte(src, s_close, ord("]"))

            return [s_close]
        if isinstance(field_spec, (list, tuple)):
            return builder.add_literals_trie(
                entry_s,
                [json.dumps(item, ensure_ascii=False) for item in field_spec],
            )

        if field_spec == "string":
            s_quote1 = builder.new_state()
            builder.add_byte(entry_s, s_quote1, ord('"'))

            s_str_body = builder.new_state()
            s_escape = builder.new_state()
            for src in (s_quote1, s_str_body):
                builder.add_range(src, s_str_body, 0x20, 0x21)
                builder.add_range(src, s_str_body, 0x23, 0x5B)
                builder.add_range(src, s_str_body, 0x5D, 0x7E)
                builder.add_byte(src, s_escape, ord("\\"))

            cls._add_utf8_multibyte(builder, (s_quote1, s_str_body), s_str_body)

            for esc_ch in ('"', "\\", "/", "b", "f", "n", "r", "t"):
                builder.add_byte(s_escape, s_str_body, ord(esc_ch))

            # Support \uXXXX unicode escapes produced by json.dumps(..., ensure_ascii=True)
            u_states = [builder.new_state() for _ in range(4)]
            builder.add_byte(s_escape, u_states[0], ord("u"))
            for idx in range(3):
                cls._add_hex_digit(builder, u_states[idx], u_states[idx + 1])
            cls._add_hex_digit(builder, u_states[3], s_str_body)

            s_quote2 = builder.new_state()
            builder.add_byte(s_quote1, s_quote2, ord('"'))
            builder.add_byte(s_str_body, s_quote2, ord('"'))
            return [s_quote2]

        if field_spec == "integer":
            s_sign = builder.new_state()
            s_digits = builder.new_state()
            builder.add_byte(entry_s, s_sign, ord("-"))
            builder.add_range(entry_s, s_digits, ord("0"), ord("9"))
            builder.add_range(s_sign, s_digits, ord("0"), ord("9"))
            builder.add_range(s_digits, s_digits, ord("0"), ord("9"))
            return [s_digits]

        if field_spec == "number":
            s_sign = builder.new_state()
            s_int = builder.new_state()
            s_dot = builder.new_state()
            s_frac = builder.new_state()
            s_exp_mark = builder.new_state()
            s_exp_sign = builder.new_state()
            s_exp_digits = builder.new_state()

            builder.add_byte(entry_s, s_sign, ord("-"))
            builder.add_range(entry_s, s_int, ord("0"), ord("9"))
            builder.add_range(s_sign, s_int, ord("0"), ord("9"))
            builder.add_range(s_int, s_int, ord("0"), ord("9"))

            builder.add_byte(s_int, s_dot, ord("."))
            builder.add_range(s_dot, s_frac, ord("0"), ord("9"))
            builder.add_range(s_frac, s_frac, ord("0"), ord("9"))

            for exp_src in (s_int, s_frac):
                builder.add_byte(exp_src, s_exp_mark, ord("e"))
                builder.add_byte(exp_src, s_exp_mark, ord("E"))
            builder.add_byte(s_exp_mark, s_exp_sign, ord("+"))
            builder.add_byte(s_exp_mark, s_exp_sign, ord("-"))
            builder.add_range(s_exp_mark, s_exp_digits, ord("0"), ord("9"))
            builder.add_range(s_exp_sign, s_exp_digits, ord("0"), ord("9"))
            builder.add_range(s_exp_digits, s_exp_digits, ord("0"), ord("9"))
            return [s_int, s_frac, s_exp_digits]

        if field_spec == "boolean":
            s_bool_end = builder.new_state()
            builder.add_literal(entry_s, s_bool_end, "true")
            builder.add_literal(entry_s, s_bool_end, "false")
            return [s_bool_end]

        if field_spec == "null":
            s_null_end = builder.new_state()
            builder.add_literal(entry_s, s_null_end, "null")
            return [s_null_end]

        raise ValueError(f"Unsupported field specification: {field_spec!r}")

    @staticmethod
    def _add_hex_digit(builder: _DfaBuilder, from_s: int, to_s: int) -> None:
        builder.add_range(from_s, to_s, ord("0"), ord("9"))
        builder.add_range(from_s, to_s, ord("a"), ord("f"))
        builder.add_range(from_s, to_s, ord("A"), ord("F"))

    @staticmethod
    def _add_utf8_multibyte(
        builder: _DfaBuilder,
        sources: Sequence[int],
        body_state: int,
    ) -> None:
        """Adds RFC-3629 multi-byte UTF-8 transitions supporting split BPE tokens."""
        c1 = builder.new_state()
        c2 = builder.new_state()
        c3 = builder.new_state()
        e0 = builder.new_state()
        ed = builder.new_state()
        f0 = builder.new_state()
        f4 = builder.new_state()

        # Continuation chain: c3 -> c2 -> c1 -> body_state
        builder.add_range(c1, body_state, 0x80, 0xBF)
        builder.add_range(c2, c1, 0x80, 0xBF)
        builder.add_range(c3, c2, 0x80, 0xBF)
        builder.add_range(e0, c1, 0xA0, 0xBF)
        builder.add_range(ed, c1, 0x80, 0x9F)  # excludes UTF-16 surrogates
        builder.add_range(f0, c2, 0x90, 0xBF)
        builder.add_range(f4, c2, 0x80, 0x8F)

        for src in sources:
            builder.add_range(src, c1, 0xC2, 0xDF)
            builder.add_byte(src, e0, 0xE0)
            builder.add_range(src, c2, 0xE1, 0xEC)
            builder.add_byte(src, ed, 0xED)
            builder.add_range(src, c2, 0xEE, 0xEF)
            builder.add_byte(src, f0, 0xF0)
            builder.add_range(src, c3, 0xF1, 0xF3)
            builder.add_byte(src, f4, 0xF4)
