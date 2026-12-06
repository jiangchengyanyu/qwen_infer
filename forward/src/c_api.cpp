#include "qwen2_api.h"
#include "qwen2_model.h"
#include "session.h"
#include "config.h"
#include "ops.h"

#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <omp.h>

//定义对应的结构体定义

struct Qwen2ModelHandle
{
    Weights weights;
    std::unique_ptr<Qwen2Model> model;
};

struct Qwen2SessionHandle
{
    Session session;
    Tensor logits;

    //构造函数
    Qwen2SessionHandle():logits(1,VOCAB_SIZE){}
};

//C_API实现
extern "C"
{
    //加载模型
    Qwen2ModelHandle* qwen2_load(const char* bin_path)
    {
        if(bin_path==nullptr)
        {
            return nullptr;
        }

        try
        {
            //形成模型hd
            auto h=std::make_unique<Qwen2ModelHandle>();

            if(!h->weights.load(bin_path))
            {
                return nullptr;
            }

            //申请模型句柄
            h->model=std::make_unique<Qwen2Model>(h->weights);

            return h.release();
        }
        catch(const std::exception& e) 
        {
        std::fprintf(stderr, "qwen2_load: %s\n", e.what());
        return nullptr;
        }
        catch (...) 
        {
        return nullptr;
        }

    }

    //释放模型
    void qwen2_free(Qwen2ModelHandle* m)
    {
        delete m;
    }

    //创建独立的session
    Qwen2SessionHandle* qwen2_new_session(Qwen2ModelHandle* m)
    {
        if(m==nullptr||!m->model)
        {
            return nullptr;
        }

        try
        {
            return new Qwen2SessionHandle();
        }
        catch(const std::exception& e) 
        {
        std::fprintf(stderr, "qwen2_session: %s\n", e.what());
        return nullptr;
        }
        catch (...) 
        {
        return nullptr;
        }

    }
    void qwen2_free_session(Qwen2SessionHandle* s)
    {
        delete s;
    }

    //重置会话
    void qwen2_session_reset(Qwen2SessionHandle* s)
    {
        if(s==nullptr)
        {
            return;
        }

        try
        {
            s->session.reset();
        }
        catch(const std::exception& e)
        {
        std::fprintf(stderr, "qwen2_session_reste: %s\n", e.what());
        return;
        }
    }

    // 推理
    void qwen2_forward_step(Qwen2ModelHandle* m, Qwen2SessionHandle* s,
                            int token_id, float* out_logits)
    {
        // 参数校验
        if (m == nullptr || !m->model ||
            s == nullptr || out_logits == nullptr)
        {
            return;
        }

        if (token_id < 0 || token_id >= VOCAB_SIZE)
        {
            std::fprintf(stderr, "Invalid token_id: %d\n", token_id);
            return;
        }

        if(s->session.layers[0].pos>=MAX_SEQ_LEN)
        {
            std::fprintf(stderr, "KV cache full (pos=%d, max=%d)\n",
                 s->session.layers[0].pos, MAX_SEQ_LEN);
            return;
        }

        //进行前向推理
        try
        {
            m->model->forward_step(s->session,token_id,s->logits);

        //将推理结果存放在调用方提供的内存
        std::memcpy(out_logits,s->logits.data(),VOCAB_SIZE*sizeof(float));
        }
        catch(const std::exception& e)
        {
        std::fprintf(stderr, "qwen2_session_forward: %s\n", e.what());
        return;
        }
        catch (...)
        {
        return;
        }

    }

    // 元信息（Go 需要知道 vocab 大小、eos id 等）
    int  qwen2_vocab_size(void)
    {
        return VOCAB_SIZE;
    }
    int  qwen2_eos_token_id(void)
    {
        return  EOS_TOKEN_ID;
    }

    //使用openmp进行优化
    void qwen2_set_threads(int n)
    {
        // 注意：不能用 omp_set_num_threads —— 它只作用于调用线程，
        // 而 Go 的 handler goroutine 跑在其它 OS 线程上。
        ops::set_threads(n);
    }

    int qwen2_max_seq_len(void) { return MAX_SEQ_LEN; }

    int qwen2_session_pos(Qwen2SessionHandle* s)
    {
        if (s == nullptr) return -1;
        return s->session.layers[0].pos;   
    }

}