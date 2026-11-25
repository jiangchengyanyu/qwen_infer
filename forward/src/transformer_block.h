#pragma once
#include "module.h"
#include "rmsnorm.h"
#include "attention.h"
#include "mlp.h"
#include "weights.h"

class TransformerBlock : public Module
{
private:
    RMSNorm input_norm_, post_norm_;
    Attention attn_;
    MLP mlp_;

public:
    TransformerBlock(const LayerWeights& lw);
    void forward(const Tensor& x, Tensor& out) const override;
    void reset() const { attn_.reset(); }
};
