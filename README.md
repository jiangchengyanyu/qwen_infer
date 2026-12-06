# qwen_infer

从零实现的 **Qwen2.5-0.5B-Instruct** 推理引擎（C++），以及基于它的高并发 HTTP 服务（Go）。

推理路径不依赖 PyTorch / llama.cpp：权重导出为裸 fp32 二进制，前向、KV cache、采样全部手写；Go 网关通过 cgo 调用共享库；Python 仅作为分词 sidecar。

## 特性

- **手写前向**：GQA 多头注意力（RoPE / causal mask）、RMSNorm、SiLU MLP、残差、tied lm_head
- **KV cache**：增量解码，O(n²) → O(n)，每请求独立 `Session`
- **采样**：temperature / top-k / top-p（C++ CLI 与 Go 服务各一套实现）
- **性能**：`-march=native` + OpenMP；128 核机器上 32 并发达 **33 tok/s**
- **服务化**：C API 共享库 → Go cgo → `net/http`；权重只读共享一份，状态每请求隔离
- **对话**：Python 侧 chat template 多轮对话

## 目录结构

```
forward/                 C++ 推理引擎
  src/
    config.h             模型超参数
    tensor.h/.cpp        二维矩阵（RAII，禁拷贝）
    ops.h/.cpp           纯数学：matvec / rms_norm / softmax / RoPE / SiLU / argmax / sample
    weights.h/.cpp       从 bin 加载 290 个张量 + 校验
    rmsnorm / linear / attention / mlp / transformer_block / qwen2_model
    session.h            每请求 KV cache 状态
    qwen2_api.h, c_api.cpp   extern "C" 接口（供 Go / Python 调用）
    main.cpp             CLI 生成入口
  scripts/               权重导出、分词、解分词、对话
llm-gateway/             Go 服务
  engine/                cgo 绑定 libqwen2.so
  sampler/               采样器（temperature / top-k / top-p）
  infer/                 prefill + decode 生成循环
  tokenizer/             分词 sidecar 及其客户端
  server/                HTTP handler
  cmd/{server,generate,loadtest,smoke}
```

## 快速开始

### 1. 导出权重（约 1.9 GB）

```bash
python forward/scripts/export_weight.py --full
# 输出：model/qwen2_0.5b_fp32.bin（290 个张量，bf16 → fp32）
```

### 2. 构建 C++

```bash
cmake -S forward -B forward/build
cmake --build forward/build -j
./forward/build/qwen2_infer 108386      # "你好" 的 token id
```

### 3. 终端对话

```bash
python forward/scripts/chat.py
```

### 4. HTTP 服务

```bash
source llm-gateway/env.sh
cd llm-gateway
PORT=8080 OMP_THREADS=4 MAX_CONCURRENT=32 go run ./cmd/server

curl -s localhost:8080/v1/chat -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"你好"}],"max_tokens":32}'
```

### 5. 压测

```bash
go run ./cmd/loadtest -c 32 -max-tokens 16
```

## 性能实测（每请求生成 16 token）

| 每请求线程 | 并发 | 吞吐 | P50 延迟 |
|---|---|---|---|
| 1 | 1 | 0.68 tok/s | 17.8s |
| 4 | 1 | 2.38 tok/s | 5.1s |
| 16 | 1 | 5.70 tok/s | 2.1s |
| 4 | 16 | 21.7 tok/s | 8.6s |
| 4 | 32 | **33.2 tok/s** | 10.8s |
| 8 | 16 | 27.5 tok/s | 6.8s |

总线程数（并发 × 每请求线程）接近核数时吞吐最佳；多请求并发比单请求堆更多线程更高效。

## 设计要点

- **权重顺序契约**：导出的 290 个张量与 C++ `fread` 顺序严格一致；`Weights::check()` 用总字节数 + 关键张量的值做双重校验，避免同尺寸张量错序。
- **KV cache 与并发**：权重只读、全进程一份；KV cache 与位置游标抽到 `Session`，每请求一份 → 一个模型实例可并发服务多个请求。
- **线程数坑**：`omp_set_num_threads()` 只作用于调用线程，在 Go 的 handler goroutine 上会失效；改用 `num_threads(n)` 子句后线程数才真正可控（见 `ops.cpp`）。
- **EOS**：`<|im_end|>` 的 id（151645）即 EOS，chat template 下模型生成结束符会自动停止。

## 说明

- `model/*.bin` 与构建产物不入库（见 `.gitignore`）。
- 依赖：C++17、CMake ≥ 3.16、OpenMP；Go 1.22+；Python 3 + `transformers`。
