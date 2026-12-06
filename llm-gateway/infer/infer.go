package infer

import (
	"errors"
	"fmt"
	"math/rand"

	"github.com/mahao/llm-gateway/engine"
	"github.com/mahao/llm-gateway/sampler"
)

// Params 一次生成的参数
type Params struct {
	MaxNewTokens int
	Sampling     sampler.Config
	Seed         int64
}

// Stream 在 session 上跑一次完整的 prefill + decode。
// 调用方负责在复用 session 前调用 Reset()。
// emit 每产出一个 token 调用一次；返回 false 表示提前停止（如客户端断开）。
func Stream(s *engine.Session, promptIDs []int, p Params, emit func(int) bool) ([]int, error) {
	// 参数校验
	if s == nil {
		return nil, errors.New("nil session")
	}
	if len(promptIDs) == 0 {
		return nil, errors.New("prompt is empty")
	}
	if p.MaxNewTokens <= 0 {
		return nil, errors.New("MaxNewTokens must be positive")
	}

	vocabSize := s.VocabSize()
	for _, id := range promptIDs {
		if id < 0 || id >= vocabSize {
			return nil, fmt.Errorf("invalid token id: %d", id)
		}
	}

	maxSeqLen := engine.MaxSeqLen()
	if maxSeqLen <= 0 {
		return nil, errors.New("invalid MaxSeqLen")
	}

	// 长度上限：KV cache 写满会越界，这里截断
	maxNew := p.MaxNewTokens
	if limit := maxSeqLen - len(promptIDs); maxNew > limit {
		maxNew = limit
	}
	if maxNew <= 0 {
		return nil, fmt.Errorf("prompt too long: %d tokens, max %d", len(promptIDs), maxSeqLen)
	}

	// prefill：逐个喂 prompt，只保留最后一次 logits
	var logits []float32
	for _, id := range promptIDs {
		logits = s.ForwardStep(id)
	}

	// decode
	rng := rand.New(rand.NewSource(p.Seed))
	eos := engine.EOSTokenID()
	out := make([]int, 0, maxNew)

	for i := 0; i < maxNew; i++ {
		next := sampler.Sample(logits, p.Sampling, rng)
		if next < 0 || next == eos {
			break
		}
		out = append(out, next)

		if emit != nil && !emit(next) {
			break
		}

		logits = s.ForwardStep(next)
	}

	return out, nil
}
