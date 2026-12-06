package main

import (
	"fmt"
	"log"
	"os"

	"github.com/mahao/llm-gateway/engine"
	"github.com/mahao/llm-gateway/infer"
	"github.com/mahao/llm-gateway/sampler"
)

func run() error {
	// 获取权重路径
	binPath := os.Getenv("QWEN2_BIN")
	if binPath == "" {
		return fmt.Errorf("QWEN2_BIN is not set")
	}

	// 设置线程数
	engine.SetThreads(16)

	// 加载权重
	e, err := engine.Load(binPath)
	if err != nil {
		return err
	}
	defer e.Close()

	// 创建 session
	s, err := e.NewSession()
	if err != nil {
		return err
	}
	defer s.Close()

	prompt := []int{108386} // "你好"

	// 用例一：贪心生成（Temperature=0 → argmax）
	got, err := infer.Stream(s, prompt, infer.Params{
		MaxNewTokens: 32,
		Sampling:     sampler.Config{Temperature: 0},
		Seed:         42,
	}, func(tok int) bool {
		fmt.Printf("%d ", tok)
		return true
	})
	fmt.Println()
	if err != nil {
		return err
	}
	if len(got) == 0 || got[0] != 3837 {
		return fmt.Errorf("greedy: expected first token 3837, got %v", got)
	}
	fmt.Println("greedy OK, len =", len(got), "pos =", s.Pos())

	// 用例二：采样（复用 session 前必须 Reset）
	s.Reset()
	got2, err := infer.Stream(s, prompt, infer.Params{
		MaxNewTokens: 32,
		Sampling:     sampler.Config{Temperature: 0.8, TopK: 50, TopP: 0.9},
		Seed:         42,
	}, func(tok int) bool {
		fmt.Printf("%d ", tok)
		return true
	})
	fmt.Println()
	if err != nil {
		return err
	}
	if len(got2) == 0 {
		return fmt.Errorf("sampling produced nothing")
	}
	fmt.Println("sampling OK, len =", len(got2))

	// 用例三：超长 prompt（不崩即通过）
	s.Reset()
	long := make([]int, 500)
	for i := range long {
		long[i] = 108386
	}
	if _, err := infer.Stream(s, long, infer.Params{
		MaxNewTokens: 32,
		Sampling:     sampler.Config{Temperature: 0},
		Seed:         1,
	}, nil); err != nil {
		fmt.Println("long prompt rejected correctly:", err)
	} else {
		fmt.Println("long prompt handled, pos =", s.Pos())
	}

	return nil
}

func main() {
	if err := run(); err != nil {
		log.Fatal(err)
	}
}
