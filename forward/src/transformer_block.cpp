#include "transformer_block.h"

TransformerBlock::TransformerBlock(const LayerWeights& lw)
    : input_norm_(lw.input_layernorm_weight.data(), HIDDEN_SIZE, RMS_NORM_EPS),
      post_norm_(lw.post_attention_layernorm_weight.data(), HIDDEN_SIZE, RMS_NORM_EPS),
      attn_(lw, NUM_HEADS, NUM_KV_HEADS, HEAD_DIM, ROPE_THETA),
      mlp_(lw)
{
}

void TransformerBlock::forward(const Tensor& x, Tensor& out,LayerKVcache& kv) const
{
    int seq_len = x.rows();

    Tensor h(seq_len, HIDDEN_SIZE);
    Tensor attn_out(seq_len, HIDDEN_SIZE);
    Tensor x1(seq_len, HIDDEN_SIZE);
    Tensor h2(seq_len, HIDDEN_SIZE);
    Tensor mlp_out(seq_len, HIDDEN_SIZE);

    // 1) input_norm → attention
    input_norm_.forward(x, h);
    attn_.forward(h, attn_out,kv);

    // 2) 第一个残差：x1 = x + attn_out
    for (int i = 0; i < x.size(); ++i)
        x1.data()[i] = x.data()[i] + attn_out.data()[i];

    // 3) post_norm → mlp
    post_norm_.forward(x1, h2);
    mlp_.forward(h2, mlp_out);

    // 4) 第二个残差：out = x1 + mlp_out
    for (int i = 0; i < x.size(); ++i)
        out.data()[i] = x1.data()[i] + mlp_out.data()[i];
}
