
package main

import (
	"fmt"
	"log"
	"math"
	"os"

	"github.com/mahao/llm-gateway/engine"
)

// Argmax 返回最大 logits 对应的 Token ID
func Argmax(logits []float32) int {
	if len(logits) == 0 {
		return -1
	}

	maxID := 0
	maxValue := logits[0]

	for i := 1; i < len(logits); i++ {
		if logits[i] > maxValue {
			maxValue = logits[i]
			maxID = i
		}
	}

	return maxID
}

func run() error {
	// 1. 获取模型权重路径
	binPath := os.Getenv("QWEN2_BIN")

	if binPath == "" {
		return fmt.Errorf("QWEN2_BIN is not set")
	}

	fmt.Println("Loading model:", binPath)

	// 2. 加载模型
	e, err := engine.Load(binPath)

	if err != nil {
		return err
	}

	defer e.Close()

	fmt.Println("Model loaded successfully")
	fmt.Println("Vocab size:", e.VocabSize())
	fmt.Println("EOS token:", engine.EOSTokenID())

	// 3. 创建推理会话
	s, err := e.NewSession()

	if err != nil {
		return err
	}

	defer s.Close()

	fmt.Println("Session created successfully")

	// 4. 输入测试 Token
	tokenID := 108386

	fmt.Println("Input token:", tokenID)

	logits := s.ForwardStep(tokenID)

	if len(logits) != e.VocabSize() {
		return fmt.Errorf("invalid logits length")
	}

	for i, v := range logits {
		if math.IsNaN(float64(v)) ||
			math.IsInf(float64(v), 0) {
			return fmt.Errorf("invalid logit at index %d", i)
		}
	}

	// 5. 获取最大概率对应的 Token
	nextToken := Argmax(logits)

	fmt.Println("Logits length:", len(logits))
	fmt.Println("Next token:", nextToken)

	// 6. 与原生 C++ 推理结果比较
	if nextToken != 3837 {
		return fmt.Errorf(
			"expected token 3837, got %d",
			nextToken,
		)
	}

	fmt.Println("Smoke test PASSED!")

	return nil
}

func main() {
	if err := run(); err != nil {
		log.Fatal(err)
	}
}
