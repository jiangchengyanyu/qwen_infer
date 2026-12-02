#!/usr/bin/env python3
# 用 ctypes 验证 libqwen2.so 与 CLI 行为一致
import ctypes
import sys

LIB_PATH = "/data/mahao/model-infer/forward/build/libqwen2.so"
BIN_PATH = b"/data/mahao/model-infer/model/qwen2_0.5b_fp32.bin"

lib = ctypes.CDLL(LIB_PATH)

# 声明签名（不声明的话 64 位指针会被截断成 int，必崩）
lib.qwen2_load.restype = ctypes.c_void_p
lib.qwen2_load.argtypes = [ctypes.c_char_p]
lib.qwen2_new_session.restype = ctypes.c_void_p
lib.qwen2_new_session.argtypes = [ctypes.c_void_p]
lib.qwen2_forward_step.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                   ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
lib.qwen2_vocab_size.restype = ctypes.c_int
lib.qwen2_free_session.argtypes = [ctypes.c_void_p]
lib.qwen2_free.argtypes = [ctypes.c_void_p]

vocab = lib.qwen2_vocab_size()
print(f"vocab_size = {vocab}")

m = lib.qwen2_load(BIN_PATH)
if not m:
    sys.exit("qwen2_load failed")
print("model loaded")

s = lib.qwen2_new_session(m)
if not s:
    sys.exit("qwen2_new_session failed")

logits = (ctypes.c_float * vocab)()
lib.qwen2_forward_step(m, s, 108386, logits)

best = max(range(vocab), key=lambda i: logits[i])
print(f"argmax = {best}   (期望 3837)")
print(f"logits[3837] = {logits[3837]:.6f}  (期望 ≈13.600)")

lib.qwen2_free_session(s)
lib.qwen2_free(m)
print("OK" if best == 3837 else "MISMATCH!")
