// A small client of the pinned public llama.h API. Read length-delimited UTF-8
// requests from stdin and print one row of token IDs or final-position logits.
#include "llama.h"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    const int max_new_tokens = std::stoi(argv[2]);
    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    auto *model = llama_model_load_from_file(argv[1], model_params);
    if (!model) return 2;
    auto *vocab = llama_model_get_vocab(model);
    auto params = llama_context_default_params();
    params.n_ctx = 0; // use the model's training context length
    params.n_batch = 512;
    params.n_threads = params.n_threads_batch = 2;
    params.type_k = params.type_v = GGML_TYPE_F32;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto *ctx = llama_init_from_model(model, params);
    if (!ctx) return 3;
    std::cout << std::setprecision(9);

    char op;
    unsigned size;
    while (std::cin >> op >> size) {
        if (std::cin.get() != '\n') return 4;
        std::string text(size, '\0');
        if (!std::cin.read(text.data(), size)) return 5;
        std::vector<llama_token> ids(size + 1);
        int n = llama_tokenize(vocab, text.data(), size, ids.data(), ids.size(), false, true);
        if (n < 0) return 6;
        if (op == 'T') {
            for (int j = 0; j < n; ++j) std::cout << ids[j] << ' ';
        } else if (op == 'L' || op == 'G') {
            llama_memory_clear(llama_get_memory(ctx), true);
            for (int offset = 0; offset < n; offset += params.n_batch) {
                const int count = std::min(n - offset, static_cast<int>(params.n_batch));
                if (llama_decode(ctx, llama_batch_get_one(ids.data() + offset, count)) != 0) return 7;
            }
            const float *logits = llama_get_logits_ith(ctx, -1);
            const int vocab_size = llama_vocab_n_tokens(vocab);
            if (op == 'L') {
                for (int j = 0; j < vocab_size; ++j) std::cout << logits[j] << ' ';
            } else {
                for (int j = 0; j < max_new_tokens; ++j) {
                    llama_token next = std::max_element(logits, logits + vocab_size) - logits;
                    std::cout << next << ' ';
                    if (next == llama_vocab_eos(vocab) || j + 1 == max_new_tokens) break;
                    if (llama_decode(ctx, llama_batch_get_one(&next, 1)) != 0) return 7;
                    logits = llama_get_logits_ith(ctx, -1);
                }
            }
        } else {
            return 8;
        }
        std::cout << '\n';
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
