#include "rmsnorm.h"
#include <stdexcept>


RMSNorm::RMSNorm(const float* w, int size, float eps)
{
    w_=w;
    size_=size;
    eps_=eps;
}


void RMSNorm::forward(const Tensor&x ,Tensor& out) const
{
    if (x.cols() != size_ || out.cols() != size_) {
        throw std::runtime_error("RMSNorm shape mismatch");
    }

    if (x.rows() != out.rows()) {
        throw std::runtime_error("RMSNorm row count mismatch");
    }
    //rms的前向

    int rows=x.rows();
    for(int r=0;r<rows;++r)
    {
        const float* x_row=x.data()+r*size_;//得到对应行的指针
        float* out_row = out.data() + r * size_;
        ops::rms_norm(x_row, w_, out_row, size_, eps_);//算的对应的一行
    }

}
