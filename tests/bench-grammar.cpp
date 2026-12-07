#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using bench_clock = std::chrono::steady_clock;

static double elapsed_us(bench_clock::time_point begin) {
    return std::chrono::duration<double, std::micro>(bench_clock::now() - begin).count();
}

static void bench_log(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

static std::string read_file(const char * path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto size = file.tellg();
    if (size <= 0 || size > std::numeric_limits<int32_t>::max()) {
        throw std::runtime_error(std::string("cannot read non-empty input file: ") + path);
    }
    std::string data(static_cast<size_t>(size), '\0');
    if (!file.seekg(0).read(data.data(), data.size())) {
        throw std::runtime_error(std::string("failed to read: ") + path);
    }
    return data;
}

static int32_t positive_int(std::string_view value, const char * name) {
    int32_t result = 0;
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end || result <= 0) {
        throw std::runtime_error(std::string("expected a positive integer for ") + name);
    }
    return result;
}

static void usage(const char * program) {
    std::cerr << "usage: " << program << " VOCAB_GGUF GRAMMAR INPUT {one|full} REPS\n"
              << "       [--max-tokens N] [--mask FILE] [--trigger REGEX]\n";
}

static void run(int argc, char ** argv) {
    const std::string_view mode(argv[4]);
    if (mode != "one" && mode != "full") {
        throw std::runtime_error("mode must be one or full");
    }
    const bool full = mode == "full";
    const int32_t reps = positive_int(argv[5], "REPS");
    int32_t max_tokens = std::numeric_limits<int32_t>::max();
    const char * mask_path = nullptr;
    const char * trigger = nullptr;
    for (int i = 6; i < argc; i += 2) {
        const std::string_view flag(argv[i]);
        if (i + 1 == argc || !*argv[i + 1]) {
            throw std::runtime_error(std::string("missing value for ") + argv[i]);
        }
        if (flag == "--max-tokens") {
            max_tokens = positive_int(argv[i + 1], argv[i]);
        } else if (flag == "--mask") {
            mask_path = argv[i + 1];
        } else if (flag == "--trigger") {
            trigger = argv[i + 1];
        } else {
            throw std::runtime_error(std::string("unknown option: ") + argv[i]);
        }
    }
    if (mask_path && !full) {
        throw std::runtime_error("--mask requires full mode");
    }
    const auto grammar = read_file(argv[2]);
    const auto text    = read_file(argv[3]);
    if (grammar.find('\0') != std::string::npos) {
        throw std::runtime_error("grammar contains a NUL byte");
    }

    auto params = llama_model_default_params();
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    const std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], params), llama_model_free);
    if (!model) {
        throw std::runtime_error("failed to load vocabulary");
    }
    const llama_vocab * vocab = llama_model_get_vocab(model.get());
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    if (n_vocab <= 0) {
        throw std::runtime_error("empty vocabulary");
    }

    const auto text_size = static_cast<int32_t>(text.size());
    const int32_t needed = llama_tokenize(vocab, text.data(), text_size, nullptr, 0, false, false);
    if (needed >= 0 || needed == std::numeric_limits<int32_t>::min()) {
        throw std::runtime_error("cannot tokenize replay input");
    }
    std::vector<llama_token> trace(-needed);
    const int32_t count = llama_tokenize(vocab, text.data(), text_size, trace.data(), -needed, false, false);
    if (count != -needed) {
        throw std::runtime_error("cannot tokenize replay input");
    }
    trace.resize(std::min(count, max_tokens));

    std::vector<llama_token_data> clean;
    if (full) {
        clean.reserve(n_vocab);
        for (llama_token id = 0; id < n_vocab; ++id) {
            clean.push_back({id, 0.0f, 0.0f});
        }
    }
    auto candidates = clean;
    const auto close_file = [](std::FILE * file) { std::fclose(file); };

    std::cout << "rep,tokens,vocab,init_us,apply_us_per_token,accept_us_per_token\n" << std::setprecision(9);
    for (int32_t rep = 0; rep < reps; ++rep) {
        auto begin = bench_clock::now();
        const std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(
            trigger ? llama_sampler_init_grammar_lazy_patterns(vocab, grammar.c_str(), "root", &trigger, 1, nullptr, 0)
                    : llama_sampler_init_grammar(vocab, grammar.c_str(), "root"),
            llama_sampler_free);
        const double init = elapsed_us(begin);
        if (!sampler) {
            throw std::runtime_error("failed to initialize grammar");
        }
        std::unique_ptr<std::FILE, decltype(close_file)> mask(nullptr, close_file);
        if (rep == 0 && mask_path) {
            mask.reset(std::fopen(mask_path, "wbx"));
            if (!mask) {
                throw std::runtime_error(std::string("mask output must be a new file and writable: ") + mask_path);
            }
        }
        double apply = 0;
        double accept = 0;
        for (size_t step = 0; step < trace.size(); ++step) {
            const llama_token token = trace[step];
            if (token < 0 || token >= n_vocab) {
                throw std::runtime_error("replay token out of vocabulary range");
            }
            if (full) {
                std::copy(clean.begin(), clean.end(), candidates.begin());
            }
            llama_token_data one = {token, 0.0f, 0.0f};
            llama_token_data_array current = {full ? candidates.data() : &one, full ? candidates.size() : 1, -1, false};

            begin = bench_clock::now();
            llama_sampler_apply(sampler.get(), &current);
            apply += elapsed_us(begin);
            if (!std::isfinite(full ? candidates[token].logit : one.logit)) {
                throw std::runtime_error("replay token rejected at step " + std::to_string(step) + ": " + std::to_string(token));
            }

            begin = bench_clock::now();
            llama_sampler_accept(sampler.get(), token);
            accept += elapsed_us(begin);
            if (mask) {
                std::fprintf(mask.get(), "%zu:", step);
                for (const auto & candidate : candidates) {
                    if (std::isfinite(candidate.logit)) {
                        std::fprintf(mask.get(), " %d", candidate.id);
                    }
                }
                std::fputc('\n', mask.get());
            }
        }
        if (mask) {
            const bool wrote = std::ferror(mask.get()) == 0;
            if (std::fclose(mask.release()) != 0 || !wrote) {
                throw std::runtime_error(std::string("failed to write mask: ") + mask_path);
            }
        }
        std::cout << rep << ',' << trace.size() << ',' << n_vocab << ',' << init << ','
                  << apply / trace.size() << ',' << accept / trace.size() << '\n';
    }
    std::cout.flush();
    if (!std::cout) {
        throw std::runtime_error("failed to write CSV");
    }
}

int main(int argc, char ** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        usage(argv[0]);
        return 0;
    }
    if (argc < 6) {
        usage(argv[0]);
        return 1;
    }

    llama_log_set(bench_log, nullptr);
    ggml_backend_load_all();
    llama_backend_init();
    int status = 0;
    try {
        run(argc, argv);
    } catch (const std::exception & error) {
        std::cerr << "bench-grammar: " << error.what() << '\n';
        status = 1;
    }
    llama_backend_free();
    return status;
}
