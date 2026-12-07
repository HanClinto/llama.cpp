# Benchmarking grammar sampling

`bench-grammar` replays a fixed text trace against a GBNF grammar using the public sampler API. It loads only the vocabulary, not model weights, and does not run inference. Unlike `test-gbnf-validator`, it measures the token sampler rather than just advancing the grammar over characters.

## Run a replay

Build with `LLAMA_BUILD_TESTS=ON` in Release mode. Commands below use a single-config build and run from the repository root:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=ON
cmake --build build --target bench-grammar

vocab=models/ggml-vocab-llama-bpe.gguf
fixtures=tests/fixtures/grammar
build/bin/bench-grammar "$vocab" grammars/chess.gbnf "$fixtures/chess.txt" one 11 > chess-one.csv
build/bin/bench-grammar "$vocab" grammars/chess.gbnf "$fixtures/chess.txt" full 11 > chess-full.csv
```

- **One candidate (`one`):** Check the replay token. This isolates the grammar check on the happy path, when the first sampled token is already valid.
- **Full vocabulary (`full`):** Mask invalid tokens across the entire vocabulary, then accept the same replay token. This isolates the grammar work of the fallback. It does not measure the failed first draw, the second draw, or how often the fallback occurs.

The CSV has one row per repetition. `init_us` measures sampler creation. `apply_us_per_token` measures candidate checks or mask construction, and `accept_us_per_token` measures state advancement. Vocabulary loading, tokenization, candidate reset, file writes, and inference are outside those timers. The grammar starts at `root`. The replay uses ordinary text tokenization without adding or parsing special tokens, and does not append EOS or require the final prefix to be a complete match. Use `--max-tokens N` to replay a shorter prefix.

## Standard workloads

These inputs are in the repository and work with the in-tree vocabulary. Run both `one` and `full`; the same grammar can stress very different work in each mode.

| Workload | Grammar and replay input | What it stresses |
| --- | --- | --- |
| Chess | [Grammar](../../grammars/chess.gbnf), [trace](../../tests/fixtures/grammar/chess.txt) | Short, cheap control. Makes overhead visible when there is little grammar work to save. The grammar checks notation, not board legality. |
| Big Stacks | [Grammar](../../tests/fixtures/grammar/big-stacks-100.gbnf), [trace](../../tests/fixtures/grammar/big-stacks.txt) | Alternatives like `a`, `aa`, and `aaa` match the same prefix. The trace keeps many branches viable and stresses stack expansion and merging. |
| PostgreSQL SELECT | [Grammar](../../grammars/postgresql-select.gbnf), [trace](../../tests/fixtures/grammar/postgresql-select.sql) | Realistic nested syntax with joins, subqueries, and PostgreSQL-specific constructs. Many alternatives expect different input, so it stresses discarding branches that do not match. |
| SQLite SELECT | [Grammar](../../grammars/sqlite-select.gbnf), [trace](../../tests/fixtures/grammar/sqlite-select.sql) | A second SQL dialect with its own expression and compound-query rules. Checks whether changes generalize beyond the PostgreSQL workload. |
| 128 lazy tools | [Grammar](../../tests/fixtures/grammar/lazy-tools-128.gbnf), [trace](../../tests/fixtures/grammar/lazy-tools-128.txt) | Starts unconstrained, branches across a synthetic catalog when the name is selected, then narrows for arguments. Requires `--trigger '<tool_call>'`. |
| 512 MCP-style lazy tools | [Grammar](../../tests/fixtures/grammar/lazy-mcp-tools-512.gbnf), [trace](../../tests/fixtures/grammar/lazy-mcp-tools-512.txt) | All names share `mcp__`; names on the same server also share a server prefix and often a resource prefix. The replay chooses a layer tool from the 128-name Photoshop-like server. Requires `--trigger '<tool_call>'`. |

The Big Stacks and SQL inputs are from the [fixtures used in #26885](https://gist.github.com/HanClinto/b853571136fd42f8e2bde4c99c831f5d/5d2cd6afbca36b4fdcc9d57318e6ac2e115047d7). The SQL traces test what the grammars accept, not what a database would accept. No database is needed or queried. For a shorter Big Stacks or SQL full-mask run, use `--max-tokens 48` on both revisions. Token boundaries and vocabulary sizes differ across GGUFs, so keep the vocabulary fixed when comparing results.

## Compare revisions

Use the same build configuration, CPU, vocabulary GGUF, grammar, and replay text on both revisions. Run short, interleaved process blocks, discard the first row per process, and report before/after medians separately for `one` and `full`. To report total grammar time, sum each row's apply and accept times before taking medians. Keep the raw CSV. Do not compare full-mask costs across different vocabularies as though the candidate arrays were the same.

Before timing changes to the sampler, run both builds with `full 1 --mask FILE` and compare the files byte-for-byte. Each row is `step: allowed_token_ids` **before** accepting the replay token at that step. Use a new output path for each run; existing files are never overwritten. Only compare masks from successful runs. Run timing comparisons without `--mask` to avoid I/O between measured steps. The CTest `test-bench-grammar` verifies behavior, not a performance threshold.

## Lazy tool-call grammars

Pass `--trigger REGEX` to use the same lazy grammar sampler as generation. The 128-tool fixture replays `files_search`. The larger fixture replays `mcp__photoshop__layers_get_properties` from 512 synthetic names across eight servers:

```sh
build/bin/bench-grammar "$vocab" "$fixtures/lazy-mcp-tools-512.gbnf" "$fixtures/lazy-mcp-tools-512.txt" full 1 \
    --trigger '<tool_call>' --mask tool.mask
```

Before the trigger, the mask leaves the vocabulary untouched. After the trigger, the mask should shrink as the replay enters the tool-call grammar. Check this when setting up a lazy trace: a trigger that never fires still allows replay to succeed. `accept` includes checking for the trigger and replaying the buffered text when it fires, but the tool suppresses debug log output. It takes one text trigger pattern; it does not construct a grammar from a tool schema or exercise a chat template.

The larger fixture uses [Claude Code's `mcp__<server>__<tool>` naming style](https://code.claude.com/docs/en/mcp) but does not use real server inventories. Shared prefixes can be factored before the grammar branches, so 512 catalog entries do not imply 512 live stacks at every name token. Both fixtures use the same small argument schema so they stress name selection rather than schema complexity. The [fixture generator](../../tests/fixtures/grammar/generate-lazy-mcp.py) is only needed to regenerate the checked-in inputs; benchmarking them needs neither Python nor MCP servers.

Use a separate end-to-end server benchmark for `/v1/responses` or `/v1/messages`. Those routes also include request conversion, template and grammar construction, model inference, and response parsing/streaming. This tool isolates the sampler after those layers have supplied the grammar and trace.
