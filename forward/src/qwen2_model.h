#pragma once
#include <vector>
#include "session.h"
#include "transformer_block.h"
#include "rmsnorm.h"
#include "linear.h"
#include "weights.h"

// 顶层模型：embedding → 24 层 → final_norm → lm_head
class Qwen2Model
{
private:
    const float* embed_;                       // [V*H]，同时当 lm_head 权重（tied）
    std::vector<TransformerBlock> blocks_;     // 24 个
    RMSNorm final_norm_;
    Linear lm_head_;

public:
    Qwen2Model(const Weights& w);
    //void reset() const;                                   // 清空所有层的 KV cache 游标
    void forward_step(Session& session,int token_id, Tensor& logits_row) const;  // 增量喂一个 token，出 [1, V]
};
