package sampler

import (
	"math/rand"
	"testing"
)

// 温度趋近 0 时必须退化成 argmax
func TestLowTemperatureIsArgmax(t *testing.T) {
	logits := []float32{1, 5, 3, 2}
	cfg := Config{Temperature: 0.01, TopK: 4, TopP: 1.0}
	rng := rand.New(rand.NewSource(42))

	for i := 0; i < 100; i++ {
		if got := Sample(logits, cfg, rng); got != 1 {
			t.Fatalf("expected 1, got %d", got)
		}
	}
}

// 温度 <= 0 直接返回 argmax
func TestZeroTemperature(t *testing.T) {
	logits := []float32{1, 5, 3, 2}
	if got := Sample(logits, Config{Temperature: 0}, rand.New(rand.NewSource(1))); got != 1 {
		t.Fatalf("expected 1, got %d", got)
	}
}

// 高概率 token 应该被明显更频繁地采到
func TestDistribution(t *testing.T) {
	logits := []float32{0, 10, 0, 0} // 下标 1 概率约等于 1
	cfg := Config{Temperature: 1.0, TopK: 4, TopP: 1.0}
	rng := rand.New(rand.NewSource(7))

	hits := 0
	for i := 0; i < 10000; i++ {
		if Sample(logits, cfg, rng) == 1 {
			hits++
		}
	}
	if hits < 9900 {
		t.Fatalf("expected index 1 most of the time, got %d/10000", hits)
	}
}

// TopK=1 等价于贪心
func TestTopK1(t *testing.T) {
	logits := []float32{1, 5, 3, 2}
	cfg := Config{Temperature: 1.0, TopK: 1, TopP: 1.0}
	rng := rand.New(rand.NewSource(1))
	for i := 0; i < 100; i++ {
		if got := Sample(logits, cfg, rng); got != 1 {
			t.Fatalf("expected 1, got %d", got)
		}
	}
}

// 空输入
func TestEmpty(t *testing.T) {
	if got := Sample(nil, Config{Temperature: 1}, rand.New(rand.NewSource(1))); got != -1 {
		t.Fatalf("expected -1, got %d", got)
	}
}
