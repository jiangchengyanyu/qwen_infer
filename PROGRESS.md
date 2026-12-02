# 项目进度与路线图

## 已完成（均有 git 提交）

- `dc09f19` 基础版本：权重导出 + 手写 C++ 前向（GQA/RoPE/KV cache）+ 采样 + OpenMP + Python 分词/对话
- `3b22462` 阶段1：抽离 `Session`，模型无状态可并发（回归验证通过，输出逐 token 一致）

## 关键事实

| 项 | 值 |
|---|---|
| 权重 bin | `/data/mahao/model-infer/model/qwen2_0.5b_fp32.bin`（1.98GB，gitignore） |
| 构建 | `cd forward && cmake -S . -B build && cmake --build build -j` |
| CLI | `./build/qwen2_infer <token_id>...`（输出新 token id） |
| 模型参数 | 24 层 / hidden 896 / 14 Q 头 / 2 KV 头 / head_dim 64 / vocab 151936 / EOS 151645 |
| 线程 | `NUM_THREADS = 16`（128 核全开反而慢） |
| Python 环境 | `/data/mahao/miniconda3/envs/vllm/bin/python3` |
| 性能基线 | 32 token ≈ 3.0s（含 prefill），约 11 tok/s |

## 阶段2（进行中）：包成 `extern "C"` 共享库

已定的设计决策：
1. **低层 API**：只暴露 `forward_step`（出 logits），采样/生成循环由 Go 侧做（为了 SSE 流式）。
2. **不透明句柄**：`Qwen2ModelHandle` / `Qwen2SessionHandle`。
3. **handle 用指针持有 Weights**（方案 a）：
   ```cpp
   struct Qwen2ModelHandle {
       Weights* weights;   // new
       Qwen2Model* model;  // new Qwen2Model(*weights)
   };
   ```

### C API（7+2 个函数）

```c
Qwen2ModelHandle*   qwen2_load(const char* bin_path);
void                qwen2_free(Qwen2ModelHandle*);
Qwen2SessionHandle* qwen2_new_session(Qwen2ModelHandle*);
void                qwen2_free_session(Qwen2SessionHandle*);
void                qwen2_session_reset(Qwen2SessionHandle*);
void                qwen2_forward_step(Qwen2ModelHandle*, Qwen2SessionHandle*, int token_id, float* out_logits);
int                 qwen2_vocab_size(void);
int                 qwen2_eos_token_id(void);
void                qwen2_set_threads(int n);
```

### 待办

- [x] `src/qwen2_api.h`（纯 C，`extern "C"` 守卫，无 C++ 头）
- [ ] `src/c_api.cpp`（用户编写中；8 个函数全在 `extern "C"` 块内）
- [x] CMakeLists 加 SHARED target `qwen2_shared`，输出 `libqwen2.so`，PIC ON
- [x] `scripts/test_c_api.py`（ctypes 验证：喂 108386，argmax == 3837）
- [ ] 编译 + 跑通 ctypes 验证（**阻塞：/tmp 卷满，Bash 不可用**）

## 阶段3（待做）：Go 网关（`llm-gateway/`）

HTTP + SSE 流式 + 有界并发（信号量限制同时推理数），cgo 调 `libqwen2.so`。

## 已知问题

- `/tmp` 所在卷满，Bash 工具不可用；重启 Claude Code 时设 `CLAUDE_CODE_TMPDIR=/data/mahao/claude-tmp`。
