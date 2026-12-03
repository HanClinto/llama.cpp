# Grammar sampler startup microbenchmark (Linux)

Compare native GBNF and the pinned LLGuidance library on equivalent short arithmetic and chess grammars. The harness loads a GGUF vocabulary only; it does not evaluate a model. It verifies that both samplers accept the same predetermined payload tokens and end-of-turn token. Engine order alternates across repetitions.

## Build

Run from the repository root. Requires CMake, Ninja, a C++ compiler, Cargo, and a compatible GGUF (the original run used `ggml-org-dev/small-test`'s `small-test-f16.gguf`). The two build directories let the harness use the native shared libraries and the exact LLGuidance wrapper from the same source revision without building a second server.

```sh
src=$PWD
run=$(mktemp -d)
model=/absolute/path/to/small-test-f16.gguf

cmake -S "$src" -B "$run/native" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
  -DLLAMA_LLGUIDANCE=OFF -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=ON
cmake --build "$run/native" --target llama-common -j 3

cmake -S "$src" -B "$run/llg" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
  -DLLAMA_LLGUIDANCE=ON -DGGML_NATIVE=OFF
CARGO_BUILD_JOBS=3 cmake --build "$run/llg" --target llguidance_ext -j 3

llg="$run/llg/llguidance/source"
bin="$run/native/bin"
c++ -std=c++17 -O3 -DNDEBUG -DLLAMA_USE_LLGUIDANCE \
  -I"$src/include" -I"$src/ggml/include" -I"$src/common" -I"$llg/parser" \
  "$src/scripts/grammar-startup.cpp" "$src/common/llguidance.cpp" \
  "$llg/target/release/libllguidance.a" -L"$bin" -Wl,-rpath,"$bin" \
  -lllama-common -lllama -lggml -lggml-base -ldl -pthread -o "$run/grammar-startup"
```

## Measure

Choose an idle CPU in your allowed affinity mask (`taskset -pc $$`). Use the same CPU for all runs.

```sh
cd "$run"
cpu=0
for mode in 0 1; do
  taskset -c "$cpu" ./grammar-startup "$model" 201 "$mode" "$mode" \
    > "warm-$mode.csv" 2> "warm-$mode.log"
done
for i in $(seq 0 9); do
  taskset -c "$cpu" ./grammar-startup "$model" 1 "$i" 1 \
    > "cold-$i.csv" 2> "cold-$i.log"
done
python3 "$src/scripts/grammar-startup-summary.py"
```

- **`full_mask` (0):** all vocabulary tokens are candidates at every step. This measures the constraint work for a full pass, not the frequency with which a server takes that path.
- **`top_one` (1):** only the known legal token is a candidate. This isolates the best case for llama.cpp's sample-first grammar check, excluding the model and the unconstrained sampler chain.
- **`init_us`:** sampler construction alone. The warm summary excludes repetition zero; the cold summary uses the first grammar in each fresh process, after vocabulary load but before LLGuidance tokenizer setup.
- **`first_mask_us`:** first grammar apply call. **`sequence_us`:** apply and accept for the payload plus end-of-turn, excluding candidate array reset. The summary also reports the median of per-trial setup plus sequence time and writes a combined CSV.

These are sampler timings, not request latency or time to first token. They do not measure tool-call trigger scanning or how often model proposals are rejected.
