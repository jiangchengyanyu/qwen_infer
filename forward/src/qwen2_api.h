#ifndef QWEN2_API_H
#define QWEN2_API_H

/*
 * Qwen2 推理引擎的 C API。
 * 纯 C 头文件：不依赖任何 C++ 类型，Go(cgo) / Python(ctypes) / C 都能直接调用。
 *
 * 用法（单请求）：
 *   Qwen2ModelHandle* m = qwen2_load(bin_path);      // 全局加载一次
 *   Qwen2SessionHandle* s = qwen2_new_session(m);    // 每个请求一个
 *   for (id in prompt) qwen2_forward_step(m, s, id, logits);
 *   ...
 *   qwen2_free_session(s); qwen2_free(m);
 */

#ifdef __cplusplus
extern "C" {
#endif

/* 不透明句柄：内部结构定义在 c_api.cpp，调用方只拿指针 */
typedef struct Qwen2ModelHandle   Qwen2ModelHandle;
typedef struct Qwen2SessionHandle Qwen2SessionHandle;

/* 加载模型（整个进程只需一次）。失败返回 NULL。*/
Qwen2ModelHandle* qwen2_load(const char* bin_path);

/* 释放模型（会同时释放它持有的权重） */
void qwen2_free(Qwen2ModelHandle* m);

/* 每个请求创建一个会话（内部含 24 层 KV cache，约 12MB） */
Qwen2SessionHandle* qwen2_new_session(Qwen2ModelHandle* m);
void qwen2_free_session(Qwen2SessionHandle* s);

/* 复用会话前清空 KV cache（pos 归零） */
void qwen2_session_reset(Qwen2SessionHandle* s);

/*
 * 前向一步：喂一个 token，输出该位置对整个词表的 logits。
 * out_logits 由调用方分配，长度必须 >= qwen2_vocab_size()。
 */
void qwen2_forward_step(Qwen2ModelHandle* m, Qwen2SessionHandle* s,
                        int token_id, float* out_logits);

/* 元信息 */
int qwen2_vocab_size(void);
int qwen2_eos_token_id(void);

int qwen2_max_seq_len(void);
int qwen2_session_pos(Qwen2SessionHandle* s);

/* 设置 OpenMP 线程数（全局生效，启动时调用一次） */
void qwen2_set_threads(int n);




#ifdef __cplusplus
}
#endif

#endif /* QWEN2_API_H */
