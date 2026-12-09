# Benchmarking grammar sampling

`bench-grammar` replays a fixed text trace against a GBNF grammar using the public sampler API. It loads only the vocabulary, not model weights, and does not run inference. Unlike `test-gbnf-validator`, it measures the token sampler rather than just advancing the grammar over characters.

## Run the recommended benchmark

From the repository root, run the suite with Python 3. No pip packages, Hyperfine, model download, or GPU are needed. Without `--after`, the runner uses CMake and an available C++ toolchain to build a static Release `bench-grammar` with dynamic backends disabled.

```sh
python3 scripts/bench_grammar.py

# Build both arms and interleave them. Both checkouts need the current replay driver.
python3 scripts/bench_grammar.py --before-source ../llama.cpp-base --out grammar-comparison

# Or compare timings from trusted prebuilt executables without claiming a speedup.
python3 scripts/bench_grammar.py --before /path/to/base/bench-grammar \
    --after /path/to/candidate/bench-grammar --out prebuilt-comparison

# Compare two complete standalone run directories, not CSV files.
python3 scripts/bench_grammar.py --compare-runs before-run after-run --out saved-comparison
```

The default run uses the in-tree vocabulary and all six workloads in both modes. It caps Big Stacks and both SQL traces at 48 tokens. Use `--only chess` for a quick check, repeat `--only` to select multiple workloads, and optionally pass `--cpu N` on Linux to pin the replay processes with `taskset`.

Before timing, the runner snapshots the grammar, trace, and single-file vocabulary GGUF in `inputs/` and uses the same copies for all replays. It validates each arm with a native full-mask replay. In A/B it requires identical consumed token IDs and ordered allowed IDs at every step. Lazy traces must start unrestricted and reach a restricted mask. A mismatch stops the run. Mask validation reads one row per arm at a time and rejects rows larger than 4 MiB.

Live A/B alternates before/after process order across blocks; use `--blocks` to change the default of four. Use `-r` or `--reps` to change the default of five replays per process, including the first replay. The first replay supplies **cold sampler init** (after vocabulary load); later replays supply **warm init**, `apply`, and `accept`. The report uses medians of block medians and computes total time from each replay's `apply + accept`, not from the separate phase medians.

Use `-o md|csv|json|jsonl` to select stdout format (default: Markdown). Each run writes `report.md`, `summary.csv`, `summary.json`, and `raw/` to a new `--out` directory (default: `build-grammar-bench-results`). JSON and JSONL include individual samples; raw CSV also keeps the cold replay and process block boundaries. On success, the runner finalizes `run.json` with fingerprints of the inputs, parity masks, and raw timing CSVs. It records the full Git commit and dirty state when known, CPU/OS and affinity when available, and the binary and CMake build evidence for automatic builds. To attach telemetry, pass an existing timestamped JSONL file with `--telemetry`. The runner copies it after timing; it does not sample hardware or require GPU tools.

Prebuilt executables must be trusted. The runner checks that each launches with `--help` before creating the output directory. Record their compiler settings and, if dynamically linked, confirm that each resolves its intended libraries. An executable hash does not establish sampler library identity, so the runner reports absolute timings but omits speedups if either arm is prebuilt. If the baseline source lacks `tests/bench-grammar.cpp`, build the current replay driver against that revision's libraries and pass the executable with `--before`. Rebuild older drivers that emit masks without consumed token IDs. The standard suite compares native GBNF builds; LLGuidance needs a separate matched-grammar comparison.

Saved comparison requires two complete standalone runs from the current artifact schema. It checks matching host settings and inputs, and requires each run's replay options to match the workload definition, including its lazy trigger where applicable. It verifies each run's archived bytes against its own manifest, including any declared telemetry, then compares the exact masks and reconstructs the summaries from the raw samples. These checks detect inconsistent bundles; they do not authenticate who produced them. Keep the full directories, including the snapshots and any automatically built binary, CMake cache and generated CMake compiler records. For prebuilt drivers, the manifest must contain the recorded path and SHA-256; the original executable need not still be present.

Saved comparisons report exact replay parity and absolute timings only, even when the recorded build settings match. The archive does not establish the effective compiler and linker options for separately built runs. For example, MSVC's `_CL_=/Ob0` can disable inlining without changing the CMake cache. Saved timings were not interleaved and may also reflect different system load or clocks; use live A/B for performance claims.

Live A/B also omits speedups if the recorded build settings (including target architecture, compiler and Release flags) or the C and C++ compiler executable paths are unknown or differ. The same applies when the CMake records show custom toolchains, project hooks, compiler or linker launchers, or extra compiler arguments in `CMAKE_C_COMPILER_ARG1` or `CMAKE_CXX_COMPILER_ARG1`. Matching records do not prove that effective per-target compiler and linker commands match; check those commands before attributing a speedup to sampler changes.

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
| PostgreSQL SELECT | [Grammar](../../grammars/postgresql-select.gbnf), [trace](../../tests/fixtures/grammar/postgresql-select.sql) | PostgreSQL-style GBNF stress fixture. The capped prefix starts with projection expressions and aliases. |
| SQLite SELECT | [Grammar](../../grammars/sqlite-select.gbnf), [trace](../../tests/fixtures/grammar/sqlite-select.sql) | SQLite-style GBNF stress fixture. The capped prefix exercises a different set of expression alternatives. |
| 128 lazy tools | [Grammar](../../tests/fixtures/grammar/lazy-tools-128.gbnf), [trace](../../tests/fixtures/grammar/lazy-tools-128.txt) | Starts unconstrained, branches across a synthetic catalog when the name is selected, then narrows for arguments. Requires `--trigger '<tool_call>'`. |
| 512 MCP-style lazy tools | [Grammar](../../tests/fixtures/grammar/lazy-mcp-tools-512.gbnf), [trace](../../tests/fixtures/grammar/lazy-mcp-tools-512.txt) | All names share `mcp__`; names on the same server also share a server prefix and often a resource prefix. The replay chooses a layer tool from the 128-name Photoshop-like server. Requires `--trigger '<tool_call>'`. |

The Big Stacks and SQL inputs are from the [fixtures used in #26885](https://gist.github.com/HanClinto/b853571136fd42f8e2bde4c99c831f5d/5d2cd6afbca36b4fdcc9d57318e6ac2e115047d7). The SQL fixtures test replay through GBNF, not full dialect syntax, schema validity, or execution safety. No database is needed or queried. For a shorter Big Stacks or SQL full-mask run, use `--max-tokens 48` on both revisions. Token boundaries and vocabulary sizes differ across GGUFs, so keep the vocabulary fixed when comparing results.

## Compare revisions

Use the same build configuration, CPU, vocabulary GGUF, grammar, and replay text on both revisions. Run short, interleaved process blocks, discard the first row per process, and report before/after medians separately for `one` and `full`. To report total grammar time, sum each row's apply and accept times before taking medians. Keep the raw CSV. Do not compare full-mask costs across different vocabularies as though the candidate arrays were the same.

Before timing changes to the sampler, run both builds with `full 1 --mask FILE` and compare the files byte-for-byte, using only successful runs. Each row is `step consumed_id: allowed_ids...`: the consumed ID is the replay token, and the ordered allowed IDs describe the mask **before** accepting it. Use a new mask path; the driver will not overwrite existing files. Time without `--mask` to avoid I/O between measured steps. Hyperfine measures whole-command latency, including startup, vocab load, and tokenization, rather than just sampler work.

CTest registers `test-bench-grammar` and `test-grammar-bench-runner`. Neither uses performance thresholds. Run the Python smoke test directly with `python3 tests/test_grammar_bench_runner.py /path/to/bench-grammar`.

## Lazy tool-call grammars

Pass `--trigger REGEX` to use the same lazy grammar sampler as generation. The 128-tool fixture replays `files_search`. The larger fixture replays `mcp__photoshop__layers_get_properties` from 512 synthetic names across eight servers:

```sh
build/bin/bench-grammar "$vocab" "$fixtures/lazy-mcp-tools-512.gbnf" "$fixtures/lazy-mcp-tools-512.txt" full 1 \
    --trigger '<tool_call>' --mask tool.mask
```

Before the trigger, the mask leaves the vocabulary untouched. After the trigger, the mask should shrink as the replay enters the tool-call grammar. Check this when setting up a lazy trace: a trigger that never fires still allows replay to succeed. `accept` includes checking for the trigger and replaying the buffered text when it fires, but the tool suppresses debug log output. It takes one text trigger pattern; it does not construct a grammar from a tool schema or exercise a chat template.

The larger fixture uses [Claude Code's `mcp__<server>__<tool>` naming style](https://code.claude.com/docs/en/mcp) but does not use real server inventories. Shared prefixes can be factored before the grammar branches, so 512 catalog entries do not imply 512 live stacks at every name token. Both fixtures use the same small argument schema so they stress name selection rather than schema complexity. The [fixture generator](../../tests/fixtures/grammar/generate-lazy-mcp.py) is only needed to regenerate the checked-in inputs; replaying them directly with `bench-grammar` needs neither Python nor MCP servers.

Use a separate end-to-end server benchmark for `/v1/responses` or `/v1/messages`. Those routes also include request conversion, template and grammar construction, model inference, and response parsing/streaming. This tool isolates the sampler after those layers have supplied the grammar and trace.
