#pragma once
#include "module.h"
#include "linear.h"
#include "weights.h"

class Attention : public Module
{
private:
    Linear q_proj_, k_proj_, v_proj_, o_proj_;
    int n_heads_, n_kv_heads_, head_dim_;
    float rope_theta_;
    float scale_;

    // KV cache：推理时的"草稿纸"，不是模型参数，所以标 mutable
    //（forward 保持 const = 不改权重，但草稿纸可以在 const 方法里写）
    mutable int pos_ = 0;                  // 已缓存的 token 数 = 下一个写入位置
    mutable Tensor k_cache_, v_cache_;     // [MAX_SEQ_LEN, n_kv_heads_*head_dim_]

public:
    Attention(const LayerWeights& lw, int n_heads, int n_kv_heads, int head_dim, float rope_theta);
    void forward(const Tensor& x, Tensor& out) const override;   // x: [1, H] 单个 token
    void reset() const { pos_ = 0; }                              // 新一轮生成前清零游标
};
