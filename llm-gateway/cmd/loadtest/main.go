package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"sort"
	"sync"
	"time"
)

type chatReq struct {
	Messages    []map[string]string `json:"messages"`
	MaxTokens   int                 `json:"max_tokens"`
	Temperature float64             `json:"temperature"`
}

type chatResp struct {
	Text             string `json:"text"`
	PromptTokens     int    `json:"prompt_tokens"`
	CompletionTokens int    `json:"completion_tokens"`
	Error            string `json:"error"`
}

func main() {
	url := flag.String("url", "http://localhost:18081/v1/chat", "chat 端点")
	concurrency := flag.Int("c", 1, "并发请求数")
	rounds := flag.Int("rounds", 1, "轮数（每轮同时发 C 个请求）")
	maxTokens := flag.Int("max-tokens", 16, "每个请求最大生成 token 数")
	prompt := flag.String("prompt", "你好", "用户输入")
	flag.Parse()

	payload, err := json.Marshal(chatReq{
		Messages:    []map[string]string{{"role": "user", "content": *prompt}},
		MaxTokens:   *maxTokens,
		Temperature: 0, // 贪心，保证确定性
	})
	if err != nil {
		panic(err)
	}

	client := &http.Client{Timeout: 300 * time.Second}

	// 预热：第一次请求要付 page-cache / 内存分配的成本，不计入测量
	if _, err := doOnce(client, *url, payload); err != nil {
		fmt.Fprintf(os.Stderr, "warmup failed: %v\n", err)
		os.Exit(1)
	}

	var (
		mu        sync.Mutex
		latencies []time.Duration
		tokSum    int64
		errCount  int
	)

	start := time.Now()
	for r := 0; r < *rounds; r++ {
		var wg sync.WaitGroup
		for i := 0; i < *concurrency; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				t0 := time.Now()
				toks, err := doOnce(client, *url, payload)
				lat := time.Since(t0)

				mu.Lock()
				latencies = append(latencies, lat)
				if err != nil {
					errCount++
				} else {
					tokSum += int64(toks)
				}
				mu.Unlock()
			}()
		}
		wg.Wait() // 一轮 = 一波同时发出的请求
	}
	wall := time.Since(start)

	sort.Slice(latencies, func(i, j int) bool { return latencies[i] < latencies[j] })
	p := func(q float64) time.Duration {
		if len(latencies) == 0 {
			return 0
		}
		i := int(float64(len(latencies)-1) * q)
		return latencies[i]
	}

	total := *concurrency * *rounds
	fmt.Printf("c=%-3d rounds=%-2d reqs=%-3d errors=%-2d wall=%7.2fs  req/s=%6.2f  tok/s=%6.2f  p50=%6.2fs p95=%6.2fs max=%6.2fs\n",
		*concurrency, *rounds, total, errCount, wall.Seconds(),
		float64(total)/wall.Seconds(),
		float64(tokSum)/wall.Seconds(),
		p(0.50).Seconds(), p(0.95).Seconds(), latencies[len(latencies)-1].Seconds())
}

func doOnce(client *http.Client, url string, payload []byte) (int, error) {
	resp, err := client.Post(url, "application/json", bytes.NewReader(payload))
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return 0, err
	}

	var cr chatResp
	if err := json.Unmarshal(body, &cr); err != nil {
		return 0, fmt.Errorf("bad response %q: %w", string(body), err)
	}
	if cr.Error != "" {
		return 0, fmt.Errorf("server error: %s", cr.Error)
	}
	return cr.CompletionTokens, nil
}
