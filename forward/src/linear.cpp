#include "linear.h"

#include <stdexcept>

Linear::Linear(const float* w, int out, int in, const float* b)
{
    w_ = w;
    b_ = b;
    out_ = out;
    in_ = in;
}

void Linear::forward(const Tensor& x, Tensor& out) const
{
    if (x.cols() != in_ || out.cols() != out_) {
        throw std::runtime_error("Linear shape mismatch");
    }
    if (x.rows() != out.rows()) {
        throw std::runtime_error("Linear row count mismatch");
    }

    int rows = x.rows();
    for (int r = 0; r < rows; ++r)
    {
        const float* x_row = x.data() + r * in_;
        float* yrow = out.data() + r * out_;

        ops::matvec(w_, x_row, yrow, out_, in_);

        if (b_ != nullptr)
        {
            for (int k = 0; k < out_; ++k)
            {
                yrow[k] += b_[k];
            }
        }
    }
}
