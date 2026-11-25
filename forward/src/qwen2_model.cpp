#include "qwen2_model.h"

#include <cstring>
#include <stdexcept>
#include <utility>

Qwen2Model::Qwen2Model(const Weights& w)
    : embed_(w.embed_tokens_weight.data()),
      final_norm_(w.final_norm_weight.data(), HIDDEN_SIZE, RMS_NORM_EPS),
      lm_head_(embed_, VOCAB_SIZE, HIDDEN_SIZE, nullptr)
{
    blocks_.reserve(NUM_LAYERS);
    for (int i = 0; i < NUM_LAYERS; ++i)
        blocks_.emplace_back(w.layers[i]);
}

void Qwen2Model::reset() const
{
    for (const auto& b : blocks_) b.reset();
}

void Qwen2Model::forward_step(int token_id, Tensor& logits_row) const
{
    if (token_id < 0 || token_id >= VOCAB_SIZE)
        throw std::runtime_error("token id out of vocab range");

    // 1) embedding 查表出 [1, H]
    Tensor x(1, HIDDEN_SIZE);
    std::memcpy(x.data(), embed_ + token_id * HIDDEN_SIZE, HIDDEN_SIZE * sizeof(float));

    // 2) 24 层乒乓 buffer
    Tensor nxt(1, HIDDEN_SIZE);
    for (int i = 0; i < NUM_LAYERS; ++i) {
        blocks_[i].forward(x, nxt);
        std::swap(x, nxt);
    }

    // 3) final_norm
    Tensor normed(1, HIDDEN_SIZE);
    final_norm_.forward(x, normed);

    // 4) tied lm_head
    lm_head_.forward(normed, logits_row);
}
