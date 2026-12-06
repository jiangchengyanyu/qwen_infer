package engine

/*
#cgo CFLAGS: -I${SRCDIR}/../../forward/src
#cgo LDFLAGS: -L${SRCDIR}/../../forward/build -lqwen2 -Wl,-rpath,${SRCDIR}/../../forward/build
#include <stdlib.h>
#include "qwen2_api.h"
*/
import "C"

import (
	"errors"
	"runtime"
	"unsafe"
)

// Engine 持有模型句柄（整个进程共享一份权重）
type Engine struct {
	handle *C.Qwen2ModelHandle
	vocab  int
}

// Load 加载模型权重
func Load(binpath string) (*Engine, error) {
	if binpath == "" {
		return nil, errors.New("empty model path")
	}

	cpath := C.CString(binpath) // Go string -> C string（需手动 free）
	defer C.free(unsafe.Pointer(cpath))

	h := C.qwen2_load(cpath)
	if h == nil {
		return nil, errors.New("qwen2_load failed")
	}

	e := &Engine{handle: h, vocab: int(C.qwen2_vocab_size())}

	runtime.SetFinalizer(e, (*Engine).Close)

	return e, nil
}

// Close 释放模型
func (e *Engine) Close() {
	if e.handle != nil {
		C.qwen2_free(e.handle)
		e.handle = nil
	}
	runtime.SetFinalizer(e, nil)
}

func (e *Engine) VocabSize() int {
	return e.vocab
}

// Session 每请求一个，持有独立 KV cache
type Session struct {
	eng *Engine // 共享，不拥有
	h   *C.Qwen2SessionHandle
}

// NewSession 创建独立会话
func (e *Engine) NewSession() (*Session, error) {
	if e == nil || e.handle == nil {
		return nil, errors.New("engine is closed")
	}

	h := C.qwen2_new_session(e.handle)
	if h == nil {
		return nil, errors.New("qwen2_new_session failed")
	}

	s := &Session{eng: e, h: h}

	runtime.SetFinalizer(s, (*Session).Close)

	return s, nil
}

// Close 释放会话资源
func (s *Session) Close() {
	if s.h != nil {
		C.qwen2_free_session(s.h)
		s.h = nil
	}
	runtime.SetFinalizer(s, nil)
}

// Reset 清空 KV cache
func (s *Session) Reset() {
	C.qwen2_session_reset(s.h)
}

// ForwardStep 喂一个 token，返回长度 = vocab 的 logits
func (s *Session) ForwardStep(tokenID int) []float32 {
	logits := make([]float32, s.eng.vocab)

	C.qwen2_forward_step(s.eng.handle, s.h, C.int(tokenID),
		(*C.float)(unsafe.Pointer(&logits[0])))

	runtime.KeepAlive(s)

	return logits
}

// SetThreads 设置 OpenMP 线程数
func SetThreads(n int) {
	if n > 0 {
		C.qwen2_set_threads(C.int(n))
	}
}

// EOSTokenID 返回结束 Token
func EOSTokenID() int {
	return int(C.qwen2_eos_token_id())
}


// MaxSeqLen KV cache 能容纳的最大 token 数
func MaxSeqLen() int { return int(C.qwen2_max_seq_len()) }

// Pos 当前 session 已缓存的 token 数
func (s *Session) Pos() int { return int(C.qwen2_session_pos(s.h)) }

// VocabSize 词表大小（来自所属 Engine）
func (s *Session) VocabSize() int { return s.eng.vocab }