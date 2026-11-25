#include "attention.h"
#include "ops.h"

#include <cmath>
#include <cstring>
#include <vector>

Attention::Attention(const LayerWeights& lw, int n_heads, int n_kv_heads, int head_dim, float rope_theta)
    : q_proj_(lw.q_proj_weight.data(), n_heads * head_dim, HIDDEN_SIZE, lw.q_proj_bias.data()),
      k_proj_(lw.k_proj_weight.data(), n_kv_heads * head_dim, HIDDEN_SIZE, lw.k_proj_bias.data()),
      v_proj_(lw.v_proj_weight.data(), n_kv_heads * head_dim, HIDDEN_SIZE, lw.v_proj_bias.data()),
      o_proj_(lw.o_proj_weight.data(), HIDDEN_SIZE, n_heads * head_dim, nullptr),
      n_heads_(n_heads),
      n_kv_heads_(n_kv_heads),
      head_dim_(head_dim),
      rope_theta_(rope_theta),
      scale_(1.0f / std::sqrt(static_cast<float>(head_dim))),
      k_cache_(MAX_SEQ_LEN, n_kv_heads * head_dim),
      v_cache_(MAX_SEQ_LEN, n_kv_heads * head_dim)
{
}

void Attention::forward(const Tensor& x, Tensor& out) const
{
    int kv_dim = n_kv_heads_ * head_dim_;   // 128

    // 1) 投影：只对当前这一个 token
    Tensor q(1, n_heads_ * head_dim_);
    Tensor k(1, kv_dim);
    Tensor v(1, kv_dim);
    q_proj_.forward(x, q);
    k_proj_.forward(x, k);
    v_proj_.forward(x, v);

    // 2) RoPE，位置 = pos_
    for (int h = 0; h < n_heads_; ++h)
        ops::apply_rotary(q.data() + h * head_dim_, head_dim_, pos_, rope_theta_);
    for (int kvh = 0; kvh < n_kv_heads_; ++kvh)
        ops::apply_rotary(k.data() + kvh * head_dim_, head_dim_, pos_, rope_theta_);

    // 3) 把 k、v 写进缓存第 pos_ 行
    std::memcpy(k_cache_.data() + pos_ * kv_dim, k.data(), kv_dim * sizeof(float));
    std::memcpy(v_cache_.data() + pos_ * kv_dim, v.data(), kv_dim * sizeof(float));

    // 4) 注意力：新 token 的 q 对缓存 [0..pos_] 的 k/v（无需 causal mask）
    int cur_len = pos_ + 1;
    Tensor attn_out(1, n_heads_ * head_dim_);
    for (int h = 0; h < n_heads_; ++h) {
        int kv_h = h / (n_heads_ / n_kv_heads_);
        const float* qh = q.data() + h * head_dim_;

        std::vector<float> scores(cur_len);
        for (int t = 0; t < cur_len; ++t) {
            const float* kh = k_cache_.data() + t * kv_dim + kv_h * head_dim_;
            float dot = 0.0f;
            for (int d = 0; d < head_dim_; ++d) dot += qh[d] * kh[d];
            scores[t] = dot * scale_;
        }
        ops::softmax(scores.data(), scores.data(), cur_len);

        float* dst = attn_out.data() + h * head_dim_;
        std::vector<float> sum_v(head_dim_, 0.0f);
        for (int t = 0; t < cur_len; ++t) {
            const float* vh = v_cache_.data() + t * kv_dim + kv_h * head_dim_;
            for (int d = 0; d < head_dim_; ++d) sum_v[d] += scores[t] * vh[d];
        }
        for (int d = 0; d < head_dim_; ++d) dst[d] = sum_v[d];
    }

    // 5) o_proj
    o_proj_.forward(attn_out, out);

    ++pos_;
}
