import math
import unittest
from dfa_logit_mask import (
    DfaEngine,
    VocabIndex,
    LogitMasker,
    DfaLogitsProcessor,
    JsonSchemaDfaCompiler,
)
from dfa_logit_mask.compiler import _DfaBuilder


class TestDfaLogitMask(unittest.TestCase):

    def test_dfa_state_transitions(self):
        dfa = DfaEngine(10, start_state=0)
        dfa.set_transition(0, ord('{'), 1)
        dfa.set_transition(1, ord('}'), 2)
        dfa.set_accepting(2, True)

        self.assertEqual(dfa.next_state(0, ord('{')), 1)
        self.assertEqual(dfa.next_state(1, ord('}')), 2)
        self.assertTrue(dfa.is_accepting(2))
        self.assertFalse(dfa.is_accepting(1))

    def test_logit_masking_against_vocab(self):
        # 1. Build simple DFA accepting only "{}"
        dfa = DfaEngine(5, start_state=0)
        dfa.set_transition(0, ord('{'), 1)
        dfa.set_transition(1, ord('}'), 2)
        dfa.set_accepting(2, True)

        # 2. Build mock token vocabulary
        vocab = VocabIndex(5)
        vocab.insert(0, b"{")
        vocab.insert(1, b"}")
        vocab.insert(2, b"hello")
        vocab.insert(3, b"123")
        vocab.insert(4, b"")

        masker = LogitMasker(dfa, vocab)

        # At start_state (0), only token 0 ("{") should be allowed
        allowed_at_0 = masker.get_allowed_tokens(0)
        self.assertEqual(allowed_at_0, [0])

        logits = [1.0, 2.0, 5.0, -1.0, 0.0]
        masked = masker.apply_mask(logits, 0)

        self.assertEqual(masked[0], 1.0)
        self.assertTrue(math.isinf(masked[1]) and masked[1] < 0)
        self.assertTrue(math.isinf(masked[2]) and masked[2] < 0)
        self.assertTrue(math.isinf(masked[3]) and masked[3] < 0)

        # Advance with token 0 -> state 1
        s1 = masker.advance(0, 0)
        self.assertEqual(s1, 1)

        # At state 1, only token 1 ("}") should be allowed
        allowed_at_1 = masker.get_allowed_tokens(s1)
        self.assertEqual(allowed_at_1, [1])

        masked_1 = masker.apply_mask(logits, s1)
        self.assertEqual(masked_1[1], 2.0)
        self.assertTrue(math.isinf(masked_1[0]))

    def test_logits_processor_pipeline(self):
        dfa = DfaEngine(5, start_state=0)
        dfa.set_transition(0, ord('A'), 1)
        dfa.set_accepting(1, True)

        vocab = VocabIndex(3)
        vocab.insert(0, b"A")
        vocab.insert(1, b"B")
        vocab.insert(2, b"C")

        masker = LogitMasker(dfa, vocab)
        processor = DfaLogitsProcessor(masker, initial_state=0)

        scores = [0.1, 0.9, 0.5]
        filtered = processor(None, scores)

        self.assertAlmostEqual(filtered[0], 0.1, places=6)
        self.assertTrue(math.isinf(filtered[1]))
        self.assertTrue(math.isinf(filtered[2]))

    def test_compile_simple_kv_schema_without_state_collision(self):
        dfa, final_state = JsonSchemaDfaCompiler.compile_simple_kv(
            {"name": "string", "age": "integer", "active": "boolean"}
        )
        valid_json = b'{"name":"alice_1","age":42,"active":false}'
        end_state = dfa.walk_bytes(0, valid_json)
        self.assertEqual(end_state, final_state)
        self.assertTrue(dfa.is_accepting(end_state))
        self.assertIsNone(dfa.walk_bytes(0, b'{"name":"alice_1","age":abc}'))

    def test_masker_state_cache_lifecycle(self):
        dfa, _ = JsonSchemaDfaCompiler.compile_simple_kv({"ok": "boolean"})
        vocab = VocabIndex(2)
        vocab.insert(0, b"{")
        vocab.insert(1, b"bad")

        masker = LogitMasker(dfa, vocab)
        self.assertEqual(masker.cache_size(), 0)
        self.assertEqual(masker.get_allowed_tokens(0), [0])
        self.assertEqual(masker.cache_size(), 1)
        self.assertEqual(masker.apply_mask([1.0, 2.0], 0)[0], 1.0)
        masker.clear_cache()
        self.assertEqual(masker.cache_size(), 0)

    def test_compiler_supports_floats_null_enums_whitespace_and_escapes(self):
        dfa, final_state = JsonSchemaDfaCompiler.compile_simple_kv(
            {
                "status": ["open", "ordered", "closed"],
                "delta": "number",
                "note": "string",
                "meta": "null",
            }
        )
        payload = (
            b'{\n'
            b'  "status": "ordered",\n'
            b'  "delta": -12.75,\n'
            b'  "note": "line1\\n\\"quoted\\"",\n'
            b'  "meta": null\n'
            b'}'
        )
        self.assertEqual(dfa.walk_bytes(0, payload), final_state)
        self.assertIsNone(
            dfa.walk_bytes(0, b'{"status":"unknown","delta":1,"note":"ok","meta":null}')
        )
        self.assertIsNone(
            dfa.walk_bytes(0, b'{"status":"open","delta":12.,"note":"ok","meta":null}')
        )

    def test_eos_gating_and_batched_state_tracking(self):
        dfa = DfaEngine(4, start_state=0)
        dfa.set_transition(0, ord("{"), 1)
        dfa.set_transition(1, ord("}"), 2)
        dfa.set_accepting(2, True)

        vocab = VocabIndex(4)
        vocab.insert(0, b"{")
        vocab.insert(1, b"}")
        vocab.insert(2, b"x")
        # token 3 reserved as <eos> (non-byte special token)

        masker = LogitMasker(dfa, vocab)
        proc = DfaLogitsProcessor(masker, initial_state=0, eos_token_id=3)

        # At state 0 (not accepting), EOS must be blocked
        step0 = proc(None, [[1.0, 2.0, 3.0, 9.0], [1.0, 2.0, 3.0, 9.0]])
        self.assertTrue(math.isinf(step0[0][3]))
        self.assertTrue(math.isinf(step0[1][3]))

        # Advance seq 0 to accepting state 2 ("{}"), seq 1 stays at state 1 ("{")
        proc.step_batch([0, 0])
        proc.step(1, batch_idx=0)
        step2 = proc(None, [[1.0, 2.0, 3.0, 9.0], [1.0, 2.0, 3.0, 9.0]])
        self.assertEqual(step2[0][3], 9.0)  # seq 0 reached accepting state -> EOS allowed
        self.assertTrue(math.isinf(step2[1][3]))  # seq 1 not accepting -> EOS still blocked

    def test_utf8_multibyte_and_split_bpe_tokens_inside_json_strings(self):
        dfa, final_state = JsonSchemaDfaCompiler.compile_simple_kv({"city": "string"})
        valid_utf8 = '{"city":"北京 / café 🚀"}'.encode("utf-8")
        self.assertEqual(dfa.walk_bytes(0, valid_utf8), final_state)

        # Split a 3-byte Chinese UTF-8 char across two BPE token slices
        prefix_state = dfa.walk_bytes(0, b'{"city":"')
        mid_state = dfa.walk_bytes(prefix_state, b"\xe5\x8c")
        self.assertIsNotNone(mid_state)
        end_state = dfa.walk_bytes(mid_state, b'\x97"}')
        self.assertEqual(end_state, final_state)

        # Reject invalid UTF-8 surrogate sequence U+D800 (ED A0 80)
        self.assertIsNone(dfa.walk_bytes(0, b'{"city":"\xed\xa0\x80"}'))

    def test_unicode_hex_escapes_and_escaped_field_keys(self):
        dfa, final_state = JsonSchemaDfaCompiler.compile_simple_kv({'k"1': "string"})
        ascii_json = b'{"k\\"1":"\\u5317\\u4eac"}'
        self.assertEqual(dfa.walk_bytes(0, ascii_json), final_state)
        self.assertIsNone(dfa.walk_bytes(0, b'{"k\\"1":"\\u53Z7"}'))

    def test_prefix_overlapping_literals_trie_and_escaped_enum(self):
        builder = _DfaBuilder()
        terminals = builder.add_literals_trie(0, ["true", "true_flag", "tr"])
        for t in terminals:
            builder.set_accepting(t)
        trie_dfa = builder.build(start_state=0)

        for valid in (b"tr", b"true", b"true_flag"):
            end_s = trie_dfa.walk_bytes(0, valid)
            self.assertIsNotNone(end_s)
            self.assertTrue(trie_dfa.is_accepting(end_s))
        self.assertIsNone(trie_dfa.walk_bytes(0, b"truex"))

        enum_dfa, final_s = JsonSchemaDfaCompiler.compile_simple_kv({"tag": ['a"b', "a"]})
        self.assertEqual(enum_dfa.walk_bytes(0, b'{"tag":"a\\"b"}'), final_s)
        self.assertEqual(enum_dfa.walk_bytes(0, b'{"tag":"a"}'), final_s)

    def test_scientific_notation_numbers(self):
        dfa, final_state = JsonSchemaDfaCompiler.compile_simple_kv({"lr": "number"})
        for valid in (b'{"lr":1e-5}', b'{"lr":-6.022E+23}', b'{"lr":0.001}'):
            self.assertEqual(dfa.walk_bytes(0, valid), final_state)
        for invalid in (b'{"lr":1e}', b'{"lr":1e+}', b'{"lr":1.e5}'):
            self.assertIsNone(dfa.walk_bytes(0, invalid))

    def test_vocab_overwrite_and_negative_id_guard(self):
        dfa, _ = JsonSchemaDfaCompiler.compile_simple_kv({"ok": "boolean"})
        vocab = VocabIndex(3)
        vocab.insert(0, b"{")
        vocab.insert(1, b"bad")
        vocab.insert(-1, b"{")  # must be ignored instead of indexing tokens[-1]
        vocab.insert(1, b"")    # overwrite slot 1 with empty token

        masker = LogitMasker(dfa, vocab)
        self.assertEqual(masker.get_allowed_tokens(0), [0])
        self.assertEqual(masker.mask_words(0), [1])

    def test_dead_state_eos_fallback_and_input_ids_auto_sync(self):
        dfa = DfaEngine(3, start_state=0)
        dfa.set_transition(0, ord("{"), 1)
        dfa.set_transition(1, ord("}"), 2)
        dfa.set_accepting(2, True)

        vocab = VocabIndex(4)
        vocab.insert(0, b"{")
        vocab.insert(1, b"}")
        vocab.insert(2, b"bad")
        # token 3 is <eos>

        masker = LogitMasker(dfa, vocab)
        proc = DfaLogitsProcessor(masker, initial_state=0, eos_token_id=3, prompt_length=2)

        # Prompt has 2 tokens [99, 98]; generated token 0 ("{") advances state 0 -> 1
        step1 = proc([[99, 98, 0]], [[1.0, 2.0, 3.0, 4.0]])
        self.assertEqual(proc.current_state, 1)
        self.assertEqual(step1[0][1], 2.0)  # "}" allowed at state 1
        self.assertTrue(math.isinf(step1[0][3]))  # EOS still blocked at state 1

        # Invalid token 2 ("bad") pushes into DEAD_STATE -> EOS must remain unmasked to prevent NaN
        step2 = proc([[99, 98, 0, 2]], [[1.0, 2.0, 3.0, 4.0]])
        self.assertEqual(proc.current_state, 0xFFFFFFFF)
        self.assertEqual(step2[0][3], 4.0)

    def test_compile_pydantic_and_json_schema(self):
        from enum import Enum
        from typing import Optional
        from pydantic import BaseModel

        class OrderSide(str, Enum):
            BUY = "buy"
            SELL = "sell"

        class TradeIntent(BaseModel):
            side: OrderSide
            qty: int
            limit_price: Optional[float]
            reduce_only: bool

        dfa, final_state = JsonSchemaDfaCompiler.compile_pydantic(TradeIntent)
        valid_null = b'{"side":"buy","qty":10,"limit_price":null,"reduce_only":false}'
        valid_float = b'{"side":"sell","qty":5,"limit_price":102.5,"reduce_only":true}'
        self.assertEqual(dfa.walk_bytes(0, valid_null), final_state)
        self.assertEqual(dfa.walk_bytes(0, valid_float), final_state)
        self.assertIsNone(
            dfa.walk_bytes(0, b'{"side":"hold","qty":10,"limit_price":null,"reduce_only":false}')
        )


if __name__ == "__main__":
    unittest.main()
