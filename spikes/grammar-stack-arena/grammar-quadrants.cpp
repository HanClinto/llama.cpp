#include "llama-grammar.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

using clock_type = std::chrono::steady_clock;

static double us(clock_type::time_point a, clock_type::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
}

static std::string read(const char * path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error(std::string("Cannot read ") + path);
    }
    return {std::istreambuf_iterator<char>(file), {}};
}

int main(int argc, char ** argv) {
    if (argc != 8 && argc != 10) {
        std::cerr << "usage: grammar-quadrants MODEL GRAMMAR INPUT {one|full} REPS MAX_TOKENS MASK_OUT_OR_DASH [TRIGGER STEP_CSV]\n";
        return 1;
    }
    const std::string mode = argv[4];
    const int reps = std::atoi(argv[5]);
    const int max_tokens = std::atoi(argv[6]);
    const auto grammar = read(argv[2]);
    const auto input = read(argv[3]);
    const bool full = mode == "full";
    const bool lazy = argc == 10;
    const char * trigger = lazy ? argv[8] : nullptr;
    if ((!full && mode != "one") || reps < 1 || max_tokens < 1 || input.empty()) {
        return 2;
    }
    std::ofstream masks;
    std::ofstream steps;
    if (lazy) {
        steps.open(argv[9]);
        if (!steps) return 3;
        steps << "rep,step,token,begin_byte,end_byte,awaiting_trigger,live_stacks,apply_us,accept_us\n";
    }
    if (full && std::string(argv[7]) != "-") {
        masks.open(argv[7]);
        if (!masks) return 3;
    }

    llama_backend_init();
    auto params = llama_model_default_params();
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], params);
    if (!model) return 4;
    const auto * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    std::vector<llama_token> trace(input.size() + 8);
    int n_trace = llama_tokenize(vocab, input.data(), input.size(), trace.data(), trace.size(), false, false);
    if (n_trace < 1) return 5;
    trace.resize(std::min(n_trace, max_tokens));
    std::vector<llama_token_data> clean;
    if (full) {
        for (int i = 0; i < n_vocab; ++i) clean.push_back({i, 0.0f, 0.0f});
    }
    auto candidates = clean;
    std::vector<size_t> offsets{0};
    if (lazy) {
        std::vector<char> piece(1024);
        for (auto token : trace) {
            const int n = llama_token_to_piece(vocab, token, piece.data(), piece.size(), 0, false);
            if (n < 1) return 5;
            offsets.push_back(offsets.back() + n);
        }
    }

    std::cout << "rep,tokens,vocab,mean_live_stacks,max_live_stacks,init_us,apply_us_per_token,accept_us_per_token\n";
    for (int rep = 0; rep < reps; ++rep) {
        auto begin = clock_type::now();
        auto * g = llama_grammar_init_impl(vocab, grammar.c_str(), "root", lazy, lazy ? &trigger : nullptr, lazy ? 1 : 0, nullptr, 0);
        const double init = us(begin, clock_type::now());
        if (!g) return 6;
        size_t sum_stacks = 0;
        size_t max_stacks = 0;
        double apply = 0;
        double accept = 0;
        for (size_t step = 0; step < trace.size(); ++step) {
            const auto token = trace[step];
            const size_t n_stacks = llama_grammar_get_stacks(g).size();
            const bool awaiting_trigger = g->awaiting_trigger;
            sum_stacks += n_stacks;
            max_stacks = std::max(max_stacks, n_stacks);
            if (full) std::copy(clean.begin(), clean.end(), candidates.begin());
            llama_token_data one{token, 0.0f, 0.0f};
            llama_token_data_array arr{full ? candidates.data() : &one, full ? candidates.size() : 1, -1, false};
            begin = clock_type::now();
            llama_grammar_apply_impl(*g, &arr);
            const double apply_step = us(begin, clock_type::now());
            apply += apply_step;
            if (!std::isfinite(full ? candidates[token].logit : one.logit)) {
                std::cerr << "Trace token rejected at step " << step << ": " << token << '\n';
                return 7;
            }
            if (rep == 0 && masks.is_open()) {
                masks << step << ':';
                for (const auto & candidate : candidates) {
                    if (std::isfinite(candidate.logit)) masks << ' ' << candidate.id;
                }
                masks << '\n';
            }
            begin = clock_type::now();
            llama_grammar_accept_impl(*g, token);
            const double accept_step = us(begin, clock_type::now());
            accept += accept_step;
            if (lazy) {
                steps << rep << ',' << step << ',' << token << ',' << offsets[step] << ',' << offsets[step + 1] << ','
                      << awaiting_trigger << ',' << n_stacks << ',' << apply_step << ',' << accept_step << '\n';
            }
        }
        llama_grammar_free_impl(g);
        std::cout << rep << ',' << trace.size() << ',' << n_vocab << ','
                  << double(sum_stacks) / trace.size() << ',' << max_stacks << ',' << init << ','
                  << apply / trace.size() << ',' << accept / trace.size() << '\n';
    }
    llama_model_free(model);
    llama_backend_free();
    if (masks.is_open()) {
        masks.close();
        if (!masks) {
            std::cerr << "Failed to write mask file: " << argv[7] << '\n';
            return 8;
        }
    }
    if (steps.is_open()) {
        steps.close();
        if (!steps) return 8;
    }
}
