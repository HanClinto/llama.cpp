# GBNF stack expansion arena spike

## Verdict: VALIDATED for stack-heavy validator workloads

The prototype interns immutable `(parent index, grammar position)` frames inside `llama_grammar_advance_stack()`. Equivalent stacks share an ID during closure discovery; surviving stacks leave the function as ordinary vectors. An already-terminal stack bypasses the arena. The change does not alter token-mask traversal, stack lifetime across tokens, or sampler cloning.

## Evidence

Both variants were built at `-O3` from upstream `ee4671584` with only the grammar translation unit changed. The benchmark ran on one CPU of `omarchy5090` while a separate GPU workload was active; it did not use model inference or the GPU. The variants passed `test-llama-grammar`, `test-grammar-parser`, and `test-grammar-integration`. Validator output and status matched byte-for-byte for valid and invalid inputs on each fixture. Complex fixtures are from the [PR #26885 gist revision](https://gist.github.com/HanClinto/b853571136fd42f8e2bde4c99c831f5d/5d2cd6afbca36b4fdcc9d57318e6ac2e115047d7).

| Validator fixture | Baseline median | Arena median | Speedup |
| --- | ---: | ---: | ---: |
| Overlapping synthetic | 30.622 ms | 28.045 ms | 1.09x |
| PostgreSQL SELECT | 24.420 ms | 18.983 ms | 1.29x |
| SQLite SELECT | 10.998 ms | 9.464 ms | 1.16x |
| Chess control | 2.064 ms | 2.048 ms | 1.01x |

Validator timings include subprocess startup, use 30 paired trials after four warmups, and alternate variant order. The inherited `scripts/grammar-startup.md` sampler benchmark also ran. A follow-up full-mask check alternated process order in six blocks, with 30 post-warmup samples per variant per block: chess 4.104 ms vs 4.113 ms; math 4.432 ms vs 4.438 ms. The simple single-candidate path showed no slowdown in the initial sampler run. The experiment compared the entire local change against baseline; it did not attribute the speedup between interned frames and the terminal fast path.

Raw output and the exact lab drivers are in `omarchy5090:~/.cache/llama-grammar-arena.F3K78e/` (`closure-results.csv`, `closure-summary.txt`, `repeat-*.csv`, `build-grammar-arena.sh`, `check-grammar-arena.py`).

## Next step

If taking this beyond a spike, measure allocations and compare the terminal shortcut alone with the arena variant to establish how much the arena independently contributes. Extend mask parity beyond the three traces below to include split UTF-8, explicit token-ID rules, and end-of-generation.

## Quadrant benchmark

`grammar-quadrants.cpp` uses the GGUF vocabulary without running inference. It times grammar initialization, applying the constraint, and accepting the chosen token separately. `run-quadrants.py` alternates builds across six paired process blocks, discards each block's first repetition, and compares the full allowed-token-ID lists byte-for-byte before timing. The same valid token trace drives both arms: one known legal candidate (happy path) or the whole vocabulary at each step (forced full mask). The latter isolates the full-mask work; it does not time a failed proposal or a second draw. Complex traces use the first 48 tokens rather than the entire SQL or synthetic input.

On Linux, build equivalent Release shared libraries for the baseline (`ee4671584`) and this variant, with LLGuidance off. Build the harness against each source and library directory, using the same compiler flags:

```sh
c++ -O3 -DNDEBUG -std=c++17 -I"$src/src" -I"$src/include" -I"$src/ggml/include" \
    grammar-quadrants.cpp -L"$build/bin" -Wl,-rpath,"$build/bin" \
    -lllama -lggml-base -o "$binary"
```

With `big-stacks-100.gbnf`, `postgres_select_fixed.gbnf`, and `postgres-valid.sql` from the pinned gist in `fixtures/`, run:

```sh
python3 run-quadrants.py ./baseline-quadrants ./arena-quadrants \
    /path/to/small-test-f16.gguf fixtures results --cpu 2
```

Use a quiet allowed CPU. The driver writes raw per-trace timings to `results/samples.csv`, plus the exact token-ID lists and per-process logs.

On the shared `omarchy5090` host, all three traces had exact allowed-token-ID parity before timing. Values below are baseline / arena in microseconds per token (apply plus accept, median of the six block medians); lower is better. Samples per build and mode: 480 for chess, 24 for each complex trace.

| Fixture | Mean / max live stacks | Single legal candidate | Full vocabulary mask |
| --- | ---: | ---: | ---: |
| Simple: chess | 4 / 4 | 0.718 / 0.730 | 1061.912 / 1051.101 |
| Complex: overlapping alternatives | 107.6 / 218 | 77.047 / 70.856 | 5266.050 / 5246.122 |
| Complex: PostgreSQL | 49.8 / 153 | 211.651 / 158.018 | 19848.662 / 17256.100 |

The simple fixture barely changes. The complex fixtures benefit more on the happy path, but PostgreSQL also shows an improvement in the forced full mask itself (apply: 19792.375 / 17214.400 us per token). Live stack count is not a standalone proxy for mask cost. These numbers exclude inference, tokenizer setup, and initialization of the grammar itself. The 2,112 raw measurement rows live in `quadrants-checked/samples.csv` in the remote experiment directory above. The checked run used `python -O`; the probe also correctly failed a mask write to `/dev/full`.

## Terminal shortcut ablation

The shortcut-only build uses the upstream vector closure for rule references and skips the worklist only for a terminal or empty stack. Against its paired baseline it did not reproduce the PostgreSQL improvement: 211.2 / 215.7 us per token on the happy path and 19.43 / 19.90 ms under the full mask (baseline / shortcut). The overlapping synthetic fixture moved by less than 1% in both modes. See `quadrants-shortcut-summary.txt` in the remote experiment directory. The runner labels its second executable `arena` even when it is the shortcut-only build.

## Lazy tool catalog

`run-lazy-catalog.py` generates a JSON-shaped lazy grammar for 128 tool names with simple arguments, including overlapping name prefixes. It uses a real lazy trigger and normal grammar initialization, including prefix factoring. It is a synthetic catalog, not the output of a particular chat template. Run it with the same probe binaries:

```sh
python3 run-lazy-catalog.py /path/to/small-test-f16.gguf lazy-results \
    ./baseline-quadrants ./arena-quadrants --cpu 2
```

The trace emits `files_search` over two tokens. It has 128 live stacks before `files`, eight before `_search`, and at most two once arguments start. In the original arena comparison, the forced full-mask median at `files` was about 5.6 ms on both builds, and at `_search` it was about 1.05 ms. The catalog runner checks exact full-mask parity before timing and records every step separately. Its forced mode masks every token after the trigger; it does not assume real decoding falls back on every token or report the actual fallback rate. Raw data for the original arena is under `lazy-catalog/` in the remote experiment directory.

## Readable version

The follow-up keeps the original LIFO traversal, terminal switch, and alternate scan. A private header implements stack representation and interning; the closure search only uses stack IDs. Materialized output vectors are moved into the result. Before moving the helper verbatim into its header, the readable version retained the PostgreSQL speedup (210.6 / 150.7 us per token happy path; 19.53 / 16.85 ms full mask). The final layout was rebuilt, passed all three grammar test binaries, and matched exact masks for chess, overlap, PostgreSQL, and the lazy catalog. In the final catalog run, checking `files` alone was 8.92 / 6.59 us and forcing the full mask was 5.49 / 5.44 ms (baseline / readable arena). See `quadrants-readable-summary.txt` and `lazy-catalog-final-summary.txt` in the remote experiment directory.
