#pragma once
#include "rmsnorm.h"
#include "attention.h"
#include "mlp.h"
#include "weights.h"
#include "session.h"

class TransformerBlock
{
private:
    RMSNorm input_norm_, post_norm_;
    Attention attn_;
    MLP mlp_;

public:
    TransformerBlock(const LayerWeights& lw);
    void forward(const Tensor& x, Tensor& out, LayerKVcache& kv) const;
};
