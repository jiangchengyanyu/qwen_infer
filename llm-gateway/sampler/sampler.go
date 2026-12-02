package sampler

import (
	"math"
	"math/rand"
	"sort"
)

// Config 采样参数
type Config struct {
	Temperature float32
	TopK        int
	TopP        float32
}

// candidate 一个候选 token
type candidate struct {
	id   int
	prob float64
}

// Sample 从 logits 采样一个 token id
func Sample(logits []float32, cfg Config, rng *rand.Rand) int {
	if len(logits) == 0 {
		return -1
	}

	// 温度 <= 0 退化成贪心（也避免除零）
	if cfg.Temperature <= 0 {
		best := 0
		for i := 1; i < len(logits); i++ {
			if logits[i] > logits[best] {
				best = i
			}
		}
		return best
	}

	temp := float64(cfg.Temperature)

	// 1) 先除温度再找 max，防止 exp 溢出
	maxLogit := math.Inf(-1)
	for _, v := range logits {
		x := float64(v) / temp
		if x > maxLogit {
			maxLogit = x
		}
	}

	// 2) softmax
	cands := make([]candidate, len(logits))
	var sum float64
	for i, v := range logits {
		p := math.Exp(float64(v)/temp - maxLogit)
		cands[i] = candidate{id: i, prob: p}
		sum += p
	}
	for i := range cands {
		cands[i].prob /= sum
	}

	// 3) top-k：按概率降序，保留前 k（同概率按下标稳定排序，保证可复现）
	sort.Slice(cands, func(i, j int) bool {
		if cands[i].prob == cands[j].prob {
			return cands[i].id < cands[j].id
		}
		return cands[i].prob > cands[j].prob
	})
	if cfg.TopK > 0 && cfg.TopK < len(cands) {
		cands = cands[:cfg.TopK]
	}

	// 4) top-p：累计概率首次达到 TopP 就截断
	if cfg.TopP > 0 && cfg.TopP < 1 {
		var cum float64
		keep := len(cands)
		for i, c := range cands {
			cum += c.prob
			if cum >= float64(cfg.TopP) {
				keep = i + 1
				break
			}
		}
		cands = cands[:keep]
	}

	// 5) 重新归一化
	var total float64
	for _, c := range cands {
		total += c.prob
	}
	if total <= 0 {
		return cands[0].id
	}

	// 6) 按 CDF 采样
	r := rng.Float64()
	var cum float64
	for _, c := range cands {
		cum += c.prob / total
		if r < cum {
			return c.id
		}
	}
	return cands[len(cands)-1].id
}
