#include "mlp.h"
#include "ops.h"

MLP::MLP(const LayerWeights& lw)
    : gate_proj_(lw.gate_proj_weight.data(), INTERMEDIATE_SIZE, HIDDEN_SIZE, nullptr),
      up_proj_(lw.up_proj_weight.data(), INTERMEDIATE_SIZE, HIDDEN_SIZE, nullptr),
      down_proj_(lw.down_proj_weight.data(), HIDDEN_SIZE, INTERMEDIATE_SIZE, nullptr)
{
}

void MLP::forward(const Tensor& x, Tensor& out) const
{
    int seq_len = x.rows();

    Tensor gate(seq_len, INTERMEDIATE_SIZE);
    Tensor up(seq_len, INTERMEDIATE_SIZE);
    Tensor gate_silu(seq_len, INTERMEDIATE_SIZE);

    gate_proj_.forward(x, gate);
    up_proj_.forward(x, up);

    // silu(gate)
    for (int s = 0; s < seq_len; ++s) {//处理多个token
        ops::silu(gate.data() + s * INTERMEDIATE_SIZE,
                  gate_silu.data() + s * INTERMEDIATE_SIZE,
                  INTERMEDIATE_SIZE);
    }

    // h = silu(gate) ⊙ up
    Tensor h(seq_len, INTERMEDIATE_SIZE);
    for (int s = 0; s < seq_len; ++s) {
        float* gs = gate_silu.data() + s * INTERMEDIATE_SIZE;
        float* up_row = up.data() + s * INTERMEDIATE_SIZE;
        float* h_row = h.data() + s * INTERMEDIATE_SIZE;
        for (int d = 0; d < INTERMEDIATE_SIZE; ++d)
            h_row[d] = gs[d] * up_row[d];
    }

    down_proj_.forward(h, out);
}
