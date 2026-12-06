#include "ops.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <utility>
#include <vector>

namespace ops
{

    // 每次 matvec 的线程数。用 num_threads 子句作用在并行区域上，
    // 不依赖「调用线程的 ICV」——否则从 Go 的其它线程调用时 omp_set_num_threads 会失效。
    static std::atomic<int> g_matvec_threads{4};

    void set_threads(int n)
    {
        if (n > 0) g_matvec_threads.store(n, std::memory_order_relaxed);
    }

    //实现基本的矩阵乘法

    void matvec(const float*w,const float*x,float *y,int out,int in)
    {
        const int nt = g_matvec_threads.load(std::memory_order_relaxed);
        #pragma omp parallel for num_threads(nt)
        for(int i=0;i<out;++i)
        {
            float sum=0.0f;
            for(int j=0;j<in;++j)
            {
                sum+=w[i*in+j]*x[j];
            }
            y[i]=sum;
        }
        

    }

    //RMSNORM

    void rms_norm(const float* x, const float* w, float* y, int n, float eps)
    {
        float sum_sq=0.0f;
        for(int i=0;i<n;++i)
        {
            sum_sq+=x[i]*x[i];
        }
        float mean_sq=sum_sq/n;
        float rms=sqrtf(mean_sq+eps);

        float inv_rms=1.0f/rms;

        for(int i=0;i<n;++i)
        {
            y[i] = x[i] * inv_rms * w[i];
        }

    }

    void softmax(const float* x, float* y, int n)
    {
        float max_val=x[0];

        for(int i=0;i<n;i++)
        {
            if(max_val<=x[i])
            {
                max_val=x[i];
            }
        }
        float sum=0.0f;
        for (int i=0;i<n;i++)
        {
            float e=expf(x[i]-max_val);
            y[i]=e;
            sum+=e;
        }
        for (int i=0;i<n;i++)
        {
            y[i]=y[i]/sum;
        }

    }

    void apply_rotary(float* x, int head_dim, int pos, float rope_theta)
    {
        int half=head_dim/2;
        for(int i=0;i<half;i++)
        {
            float inv_freq = 1.0f / powf(rope_theta, (2.0f * i) / head_dim);
            float theta = pos * inv_freq;
            float c = cosf(theta);
            float s = sinf(theta);

            float x0 = x[i];
            float x1 = x[i + half];

            x[i]         = x0 * c - x1 * s;
            x[i + half]  = x0 * s + x1 * c;
        }
    }

    static float rand_f(uint64_t& s) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        uint64_t r = s;
        return static_cast<float>(r) / 18446744073709551616.0f;
    }

    // 逐元素 SiLU：y[i] = x[i] * sigmoid(x[i]) = x[i] / (1 + exp(-x[i]))
    void silu(const float* x, float* y, int n)
    {
        for(int i=0;i<n;i++)
        {
            float xi=x[i];
            y[i]=xi/(1.0f+expf(-xi));
        }
    }

    // 找到数组里最大值下标
    int argmax(const float* x, int n)
    {
        int best_idx=0;
        float max_val=x[0];
        for(int i=1;i<n;i++)
        {
            if(x[i]>max_val)
            {
                max_val=x[i];
                best_idx=i;
            }
        }
        return best_idx;
    }

    int sample(const float* logits, int n, float temperature, int top_k, float top_p, uint64_t& rng_state)
    {
        // 1) 温度 + softmax
        std::vector<float> probs(n);
        for (int i = 0; i < n; ++i)
            probs[i] = logits[i] / temperature;
        ops::softmax(probs.data(), probs.data(), n);

        // 2) top-k：把 (概率, 下标) 建表，用 nth_element 分区取前 k 大，再排序
        int k = std::min(top_k, n);
        std::vector<std::pair<float, int>> prob_idx;
        prob_idx.reserve(n);
        for (int i = 0; i < n; ++i)
            prob_idx.emplace_back(probs[i], i);

        std::nth_element(prob_idx.begin(), prob_idx.begin() + k, prob_idx.end(),
            [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first; });
        prob_idx.resize(k);
        std::sort(prob_idx.begin(), prob_idx.end(),
            [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first; });

        // 3) top-p：按概率从大到小累加，超过 top_p 就截断
        float sum = 0.0f;
        size_t keep = prob_idx.size();
        for (size_t i = 0; i < prob_idx.size(); ++i) {
            sum += prob_idx[i].first;
            if (sum >= top_p) { keep = i + 1; break; }
        }
        prob_idx.resize(keep);

        // 4) 归一化 + 构建 CDF
        float total = 0.0f;
        for (const auto& p : prob_idx) total += p.first;
        if (total < 1e-12f)
            return ops::argmax(logits, n);

        std::vector<float> cdf(prob_idx.size());
        float acc = 0.0f;
        for (size_t i = 0; i < prob_idx.size(); ++i) {
            acc += prob_idx[i].first / total;
            cdf[i] = acc;
        }

        // 5) 按 CDF 采样
        float u = rand_f(rng_state);
        for (size_t i = 0; i < cdf.size(); ++i)
            if (cdf[i] > u) return prob_idx[i].second;
        return prob_idx.back().second;
    }


}//namespace ops