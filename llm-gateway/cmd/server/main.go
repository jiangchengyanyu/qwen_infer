package main

import (
	"context"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"syscall"
	"time"

	"github.com/mahao/llm-gateway/engine"
	"github.com/mahao/llm-gateway/server"
	"github.com/mahao/llm-gateway/tokenizer"
)

func envInt(name string, def int) int {
	if v := os.Getenv(name); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			return n
		}
	}
	return def
}

func run() error {
	binPath := os.Getenv("QWEN2_BIN")
	if binPath == "" {
		return fmt.Errorf("QWEN2_BIN is not set")
	}

	scriptPath := os.Getenv("SIDECAR_SCRIPT")
	if scriptPath == "" {
		scriptPath = "/data/mahao/model-infer/llm-gateway/tokenizer/sidecar.py"
	}

	port := envInt("PORT", 8080)
	maxConcurrent := envInt("MAX_CONCURRENT", 16)
	ompThreads := envInt("OMP_THREADS", 2)

	// 并发 × 线程数 应远小于核数：16 × 2 = 32 < 128
	engine.SetThreads(ompThreads)

	log.Printf("loading model from %s ...", binPath)
	eng, err := engine.Load(binPath)
	if err != nil {
		return fmt.Errorf("load model: %w", err)
	}
	defer eng.Close()
	log.Printf("model loaded, vocab=%d", eng.VocabSize())

	tok, err := tokenizer.New(os.Getenv("SIDECAR_PYTHON"), scriptPath)
	if err != nil {
		return fmt.Errorf("start tokenizer sidecar: %w", err)
	}
	defer tok.Close()
	log.Printf("tokenizer sidecar ready")

	srv := server.New(eng, tok, maxConcurrent)

	httpSrv := &http.Server{
		Addr:         fmt.Sprintf(":%d", port),
		Handler:      srv.Routes(),
		ReadTimeout:  10 * time.Second,
		WriteTimeout: 120 * time.Second,
	}

	errCh := make(chan error, 1)
	go func() {
		log.Printf("listening on :%d (max_concurrent=%d, omp_threads=%d)",
			port, maxConcurrent, ompThreads)
		errCh <- httpSrv.ListenAndServe()
	}()

	// 优雅关闭：Ctrl-C / SIGTERM
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)

	select {
	case err := <-errCh:
		return err
	case <-sigCh:
		log.Printf("shutting down ...")
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		return httpSrv.Shutdown(ctx)
	}
}

func main() {
	if err := run(); err != nil && err != http.ErrServerClosed {
		log.Fatal(err)
	}
}
