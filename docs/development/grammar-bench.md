# Benchmarking grammar sampling

`bench-grammar` replays a fixed text trace against a GBNF grammar using the public sampler API. It loads only the vocabulary, not model weights, and does not run inference. Unlike `test-gbnf-validator`, it measures the token sampler rather than just advancing the grammar over characters.

## Run the recommended benchmark

Build `bench-grammar` in Release mode and pass its path to the Python 3 runner. The same CMake options should be used for both revisions. Static builds avoid accidentally loading the same shared llama.cpp library in both arms.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=ON -DBUILD_SHARED_LIBS=OFF -DGGML_BACKEND_DL=OFF
cmake --build build --config Release --target bench-grammar
python3 scripts/bench_grammar.py build/bin/bench-grammar

# Compare two trusted builds in the same run.
python3 scripts/bench_grammar.py build/bin/bench-grammar \
    --before ../llama.cpp-base/build/bin/bench-grammar --out build-grammar-comparison
```

For multi-config Windows builds, use `build/bin/Release/bench-grammar.exe`. The default run uses the in-tree vocabulary and all four workloads in both modes. It caps Big Stacks and PostgreSQL at 48 tokens. Use `--only chess` for a quick check or repeat `--only` to select workloads. No packages, model downloads, or GPU are needed.

Before timing, the runner validates each arm with a native full-mask replay. A/B requires identical consumed token IDs and ordered masks immediately before each consumed token. It does not check the final post-replay mask or whether generation could end there. Lazy traces must start unrestricted and reach a restricted mask. A mismatch stops the run. Do not change the inputs or rebuild either binary while the benchmark is running.

Live A/B alternates before/after process order across blocks; use `--blocks` to change the default of four. Like `llama-bench`, `-r` / `--repetitions` counts measured repetitions after warm-up (default: five per process). The separate first replay supplies **cold sampler init** after vocabulary load; the measured repetitions supply **warm init**, `apply`, and `accept`. The report uses medians of block medians and computes total time from each replay's `apply + accept`, not from the separate phase medians.

Use `-o md|csv|json|jsonl` to select the summary on stdout (default: Markdown). The output directory contains `report.md`, `summary.csv`, raw per-process CSVs and masks, and `run.json` with the command, host, and input and binary hashes. Record source revisions and compiler settings alongside any published results. The report shows absolute timings rather than claiming speedups from binary hashes. If using shared builds, verify which libraries each executable loads. Older drivers without consumed IDs in their masks must be rebuilt with the current driver. LLGuidance needs a separate matched-grammar comparison.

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

These workloads work offline with the in-tree vocabulary. The runner generates the lazy tool grammar and trace in the output directory before replay; both arms reuse the same files.

| Workload | Grammar and replay input | What it stresses |
| --- | --- | --- |
| Chess | [Grammar](../../grammars/chess.gbnf), [trace](../../tests/fixtures/grammar/chess.txt) | Short, cheap control. Makes overhead visible when there is little grammar work to save. The grammar checks notation, not board legality. |
| Big Stacks | [Grammar](../../tests/fixtures/grammar/big-stacks-100.gbnf), [trace](../../tests/fixtures/grammar/big-stacks.txt) | Alternatives like `a`, `aa`, and `aaa` match the same prefix. The trace keeps many branches viable and stresses stack expansion and merging. |
| PostgreSQL SELECT | [Grammar](../../tests/fixtures/grammar/postgresql-select.gbnf), [trace](../../tests/fixtures/grammar/postgresql-select.sql) | PostgreSQL-style GBNF stress fixture. The capped prefix starts with projection expressions and aliases. |
| 512 MCP-style lazy tools | Generated with `--only tools-512` | Goes from unconstrained text to a tool call with many shared name prefixes, then a small argument schema. No MCP servers are used. |

The Big Stacks and SQL inputs are from the [fixtures used in #26885](https://gist.github.com/HanClinto/b853571136fd42f8e2bde4c99c831f5d/5d2cd6afbca36b4fdcc9d57318e6ac2e115047d7). The SQL fixture tests GBNF replay, not full dialect syntax, schema validity, or execution safety. No database is queried. Token boundaries and vocabulary sizes differ across GGUFs, so keep the vocabulary fixed when comparing results.

## Compare revisions

Use the same build configuration, CPU, vocabulary GGUF, grammar, and replay text on both revisions. Run short, interleaved process blocks, leave the first row per process out of the warm statistics, and report before/after medians separately for `one` and `full`. To report total grammar time, sum each row's apply and accept times before taking medians. Keep the raw CSV. Do not compare full-mask costs across different vocabularies as though the candidate arrays were the same.

Before timing changes to the sampler, run both builds with `full 1 --mask FILE` and compare the files byte-for-byte, using only successful runs. Each row is `step consumed_id: allowed_ids...`: the consumed ID is the replay token, and the ordered allowed IDs describe the mask **before** accepting it. Use a new mask path; the driver will not overwrite existing files. Time without `--mask` to avoid I/O between measured steps. Hyperfine measures whole-command latency, including startup, vocab load, and tokenization, rather than just sampler work.

CTest registers `test-bench-grammar` and `test-grammar-bench-runner`. Neither uses performance thresholds. Run the Python smoke test directly with `python3 tests/test_grammar_bench_runner.py /path/to/bench-grammar`.

## Lazy tool-call grammars

The tool fixture replays `mcp__photoshop__layers_get_properties` from 512 synthetic names across eight servers. The runner saves `lazy-mcp-tools-512.gbnf` and `lazy-mcp-tools-512.txt` in `--out`; for direct replay, pass those paths and `--trigger '<tool_call>'` to `bench-grammar`. `accept` includes checking for the trigger and replaying buffered text when it fires. It does not build a grammar from real tool schemas or exercise a chat template.

Use a separate end-to-end server benchmark for `/v1/responses` or `/v1/messages`. Those routes also include request conversion, template and grammar construction, model inference, and response parsing/streaming. This tool isolates the sampler after those layers have supplied the grammar and trace.
