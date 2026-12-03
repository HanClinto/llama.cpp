#include "llama.h"
#include "sampling.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

using clock_type = std::chrono::steady_clock;
static double us(clock_type::time_point a, clock_type::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
}

struct fixture {
    const char * name;
    const char * gbnf;
    const char * lark;
    const char * payload;
};

const fixture cases[] = {
    {"math", R"(root ::= [0-9]+ (" + " [0-9]+)*)", "%llguidance {}\nstart: /[0-9]+( \\+ [0-9]+)*/\n", "4 + 4"},
    {"chess", R"(root ::= move
move ::= (pawn | nonpawn | castle) [+#]?
nonpawn ::= [NBKQR] [a-h]? [1-8]? "x"? [a-h] [1-8]
pawn ::= ([a-h] "x")? [a-h] [1-8] ("=" [NBKQR])?
castle ::= "O-O" "-O"?
)", R"(%llguidance {}
start: (pawn | nonpawn | castle) /[+#]/?
nonpawn: /[NBKQR][a-h]?[1-8]?x?[a-h][1-8]/
pawn: /([a-h]x)?[a-h][1-8](=[NBKQR])?/
castle: /O-O(-O)?/
)", "Nf3"},
};

int main(int argc, char ** argv) {
    if (argc != 5) return 1;
    llama_backend_init();
    auto params = llama_model_default_params();
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], params);
    if (!model) return 2;
    auto * vocab = llama_model_get_vocab(model);
    const auto n = llama_vocab_n_tokens(vocab);
    const int reps = std::atoi(argv[2]);
    const int order = std::atoi(argv[3]);
    const bool top_one = std::atoi(argv[4]);
    std::vector<llama_token_data> clean;
    for (int i = 0; i < n; ++i) clean.push_back({i, 0.0f, 0.0f});
    auto candidates = clean;
    std::cout << "mode,case,engine,rep,init_us,first_mask_us,sequence_us,payload_tokens,vocab\n";
    for (int rep = 0; rep < reps; ++rep) {
        for (const auto & f : cases) {
            std::vector<llama_token> toks(64);
            auto nt = llama_tokenize(vocab, f.payload, std::char_traits<char>::length(f.payload), toks.data(), toks.size(), false, false);
            if (nt < 1) return 3;
            toks.resize(nt);
            toks.push_back(llama_vocab_eot(vocab));
            for (int i = 0; i < 2; ++i) {
                const bool llg = (i + rep + order) % 2;
                auto a = clock_type::now();
                auto * sampler = llg ? llama_sampler_init_llg(vocab, "lark", f.lark) : llama_sampler_init_grammar(vocab, f.gbnf, "root");
                auto b = clock_type::now();
                if (!sampler) return 4;
                double first = 0, total = 0;
                for (size_t j = 0; j < toks.size(); ++j) {
                    if (!top_one) std::copy(clean.begin(), clean.end(), candidates.begin());
                    llama_token_data one{toks[j], 0.0f, 0.0f};
                    llama_token_data_array arr{top_one ? &one : candidates.data(), top_one ? 1 : candidates.size(), -1, false};
                    auto s = clock_type::now();
                    llama_sampler_apply(sampler, &arr);
                    auto e = clock_type::now();
                    if ((top_one ? one.logit : candidates[toks[j]].logit) != 0) {
                        std::cerr << "expected token rejected: " << f.name << " llg=" << llg << " index=" << j << " tok=" << toks[j] << '\n';
                        return 5;
                    }
                    llama_sampler_accept(sampler, toks[j]);
                    if (j == 0) first = us(s, e);
                    total += us(s, clock_type::now());
                }
                llama_sampler_free(sampler);
                std::cout << (top_one ? "top_one" : "full_mask") << ',' << f.name << ',' << (llg ? "llguidance" : "gbnf") << ',' << rep << ',' << us(a,b) << ',' << first << ',' << total << ',' << nt << ',' << n << '\n';
            }
        }
    }
    llama_model_free(model);
    llama_backend_free();
}
