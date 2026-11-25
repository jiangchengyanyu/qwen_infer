#pragma once
#include "linear.h"
#include "weights.h"
#include "session.h"

class Attention
{
private:
    Linear q_proj_, k_proj_, v_proj_, o_proj_;
    int n_heads_, n_kv_heads_, head_dim_;
    float rope_theta_;
    float scale_;

public:
    Attention(const LayerWeights& lw, int n_heads, int n_kv_heads, int head_dim, float rope_theta);
    void forward(const Tensor& x, Tensor& out, LayerKVcache& kv) const;   // x: [1, H] 单个 token
};
