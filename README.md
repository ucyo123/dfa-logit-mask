# dfa-logit-mask

Small byte-level DFA logit masker for constrained JSON decoding in local LLM pipelines.

Compiles flat JSON schemas (or Pydantic v2 models) into a byte-level transition table, walks the tokenizer's prefix trie to build a packed 64-bit allowed-token bitmask per DFA state, and sets invalid token logits to `-inf` before Softmax:

$$\text{logits}'_i = \begin{cases} \text{logits}_i & \text{if } \text{walk}(\delta, s, \text{token}_i) \neq \bot \\ -\infty & \text{otherwise} \end{cases}$$

```text
JSON Schema / Pydantic BaseModel
               |
               v
  +-------------------------+
  | compiler.py             |
  |  - monotonic state IDs  |
  |  - RFC-3629 UTF-8 bytes |
  |  - \uXXXX & enum trie   |
  +------------+------------+
               |
               v
  +-------------------------+       +----------------------+
  | Rust _core (PyO3)       | <---> | VocabIndex (Trie)    |
  |  - DFS dead-branch trim |       |  - raw token bytes   |
  |  - u64 packed bitmask   |       +----------------------+
  |  - trailing_zeros scan  |
  |  - per-state cache      |
  +------------+------------+
               |
               v
  +-------------------------+
  | DfaLogitsProcessor      |
  |  - batch state tracking |
  |  - EOS gating + sync    |
  +-------------------------+
```

## Install & Test

Pure-Python fallback works immediately without a Rust toolchain:

```bash
PYTHONPATH=python python -m unittest discover -s tests -v
PYTHONPATH=python python examples/pydantic_mask_demo.py
```

With the native Rust extension (recommended for large vocabularies):

```bash
pip install maturin pytest pydantic
maturin develop --release
cargo test --lib
pytest -v
```

## Quickstart

```python
from enum import Enum
from typing import Optional
from pydantic import BaseModel
from dfa_logit_mask import DfaLogitsProcessor, JsonSchemaDfaCompiler, LogitMasker, VocabIndex

class Side(str, Enum):
    BUY = "buy"
    SELL = "sell"

class Order(BaseModel):
    side: Side
    qty: int
    limit_price: Optional[float]

dfa, final_state = JsonSchemaDfaCompiler.compile_pydantic(Order)

vocab = VocabIndex(vocab_size=4)
vocab.insert(0, b"{")
vocab.insert(1, b'"side":"buy","qty":1,"limit_price":null}')
vocab.insert(2, b"invalid")
# token 3 reserved for <eos>

masker = LogitMasker(dfa, vocab)
processor = DfaLogitsProcessor(masker, initial_state=0, eos_token_id=3)

print(processor(None, [0.5, 1.2, 5.0, 2.0]))  # [0.5, -inf, -inf, -inf]
```

## What It Supports

- Flat JSON object schemas with ordered keys (including optional JSON whitespace).
- Field types: `string` (ASCII escapes, `\uXXXX`, and RFC-3629 multi-byte UTF-8 supporting split BPE tokens), `integer`, `number` (decimals and `e`/`E` scientific notation), `boolean`, `null`.
- String `enum` lists compiled via a shared prefix trie (collision-free even for overlapping prefixes).
- `compile_json_schema` and `compile_pydantic` with `$ref`/`$defs` and `Optional[...]` (`anyOf`).
- Accepting-state EOS gating, per-sequence batch state tracking, optional `prompt_length` auto-sync from `input_ids`, and `DEAD_STATE` EOS fallback (`allow_eos_on_dead_state=True`) so a forced bad token doesn't turn every logit into `-inf` and produce `NaN`s.

## Benchmarks

Run `PYTHONPATH=python python benches/bench_bitmask.py` to measure schema compile time, cold mask computation, and cached state hits against a synthetic 8,192-token BPE-like vocabulary.

Measured locally on the **pure-Python fallback** (no Rust extension loaded):

| Vocab | Backend | Compile | Cold Mask | Warm Cache Hit |
| :--- | :--- | ---: | ---: | ---: |
| 8,192 | `python-fallback` | 0.399 ms | 1.816 ms | 0.0001 ms |

Cold mask computation walks the prefix trie (pruning subtrees on dead transitions) and is **not** $O(1)$; only repeated visits to an already-cached DFA state are $O(1)$ lookups. Native Rust PyO3 timings on Llama-3-scale vocabularies (128k tokens) still need to be captured via `benches/bench_bitmask.py` after `maturin develop --release`.

## Non-goals & Limitations

- Only flat JSON objects with fixed key order are supported right now—no nested objects, recursive schemas, arbitrary arrays, regex patterns, or `additionalProperties`.
- Because `DfaEngine` stores a dense `num_states * 256` `u32` transition table in Rust, memory grows linearly with state count (fine for flat schemas, unsuitable for huge general grammars).
- If you need full context-free grammar (CFG) support, nested schemas, or GPU-overlapped bitmasking inside vLLM/SGLang, use `xgrammar` or `llguidance`.

## License

Apache-2.0 — see [LICENSE](LICENSE).
