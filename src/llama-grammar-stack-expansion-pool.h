#pragma once

#include "llama-grammar.h"

#include <algorithm>
#include <unordered_map>

// Share temporary stack frames while exploring rule alternatives in one stack expansion.
// Interning (parent, pos) makes the top frame ID identify the whole stack.
class grammar_stack_expansion_pool {
public:
    using id = size_t;
    static constexpr id empty = 0;

    id push(id parent, const llama_grammar_element * pos) {
        auto [it, inserted] = ids.try_emplace(frame{parent, pos}, frames.size());
        if (inserted) {
            frames.push_back(it->first);
            seen.push_back(false);
        }
        return it->second;
    }

    id push_stack(const llama_grammar_stack & stack) {
        id top = empty;
        for (const auto * pos : stack) {
            top = push(top, pos);
        }
        return top;
    }

    bool visit(id top) {
        if (seen[top]) {
            return false;
        }
        seen[top] = true;
        return true;
    }

    id pop(id top) const { return frames[top].parent; }
    const llama_grammar_element * peek(id top) const { return frames[top].pos; }

    // Convert a shared stack to the vector representation kept between tokens.
    llama_grammar_stack materialize(id top) const {
        llama_grammar_stack stack;
        for (; top != empty; top = pop(top)) {
            stack.push_back(peek(top));
        }
        std::reverse(stack.begin(), stack.end());
        return stack;
    }

private:
    struct frame {
        id parent;
        const llama_grammar_element * pos;

        bool operator==(const frame & other) const {
            return parent == other.parent && pos == other.pos;
        }
    };
    struct frame_hash {
        size_t operator()(const frame & f) const {
            return std::hash<const llama_grammar_element *>{}(f.pos) ^ (f.parent * 0x9e3779b9U);
        }
    };
    std::vector<frame> frames{{empty, nullptr}};
    std::vector<bool> seen{false};
    std::unordered_map<frame, id, frame_hash> ids;
};
