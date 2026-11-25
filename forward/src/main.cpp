#include <iostream>
#include <vector>
#include <cstdlib>
#include <omp.h>
#include "config.h"
#include "weights.h"
#include "qwen2_model.h"
#include "session.h"
#include "ops.h"
#include <chrono>

int main(int argc, char** argv)
{
    omp_set_num_threads(NUM_THREADS);
    if (argc < 2) {
        std::cerr << "Usage: ./qwen2_infer <token_id> <token_id> ...\n";
        return 1;
    }

    std::vector<int> prompt;
    for (int i = 1; i < argc; ++i)
        prompt.push_back(std::atoi(argv[i]));

    Weights w;
    if (!w.load(WEIGHT_BIN_PATH)) {
        std::cerr << "load weights failed\n";
        return 1;
    }
    Qwen2Model model(w);
    Session session;

    Tensor logits_row(1, VOCAB_SIZE);

    // prefill：逐 token 喂 prompt
    for (int id : prompt)
        model.forward_step(session, id, logits_row);

    uint64_t rng_state = std::chrono::steady_clock::now().time_since_epoch().count();
    // decode：采样生成
    for (int step = 0; step < MAX_NEW_TOKENS; ++step) {
        int next = ops::sample(logits_row.data(), VOCAB_SIZE,TEMPERATURE,top_k,top_p,rng_state);
        if (next == EOS_TOKEN_ID) break;
        std::cout << next << " ";
        std::cout.flush();
        model.forward_step(session, next, logits_row);
    }
    std::cout << "\n";
    return 0;
}
