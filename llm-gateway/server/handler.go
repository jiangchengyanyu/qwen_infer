package server

import (
	"encoding/json"
	"log"
	"net/http"
	"time"

	"github.com/mahao/llm-gateway/engine"
	"github.com/mahao/llm-gateway/infer"
	"github.com/mahao/llm-gateway/sampler"
	"github.com/mahao/llm-gateway/tokenizer"
)

// ChatRequest 请求体。用指针区分「没传」和「显式传 0」
// （temperature=0 是合法值，表示贪心；不能和「缺省」混为一谈）
type ChatRequest struct {
	Messages    []tokenizer.Message `json:"messages"`
	Temperature *float32            `json:"temperature,omitempty"`
	TopK        *int                `json:"top_k,omitempty"`
	TopP        *float32            `json:"top_p,omitempty"`
	MaxTokens   *int                `json:"max_tokens,omitempty"`
}

type ChatResponse struct {
	Text             string `json:"text"`
	PromptTokens     int    `json:"prompt_tokens"`
	CompletionTokens int    `json:"completion_tokens"`
}

type errorResponse struct {
	Error string `json:"error"`
}

// Server 持有共享的引擎和分词器，以及一个并发信号量
type Server struct {
	eng *engine.Engine
	tok *tokenizer.Client
	sem chan struct{}
}

func New(eng *engine.Engine, tok *tokenizer.Client, maxConcurrent int) *Server {
	if maxConcurrent <= 0 {
		maxConcurrent = 1
	}
	return &Server{
		eng: eng,
		tok: tok,
		sem: make(chan struct{}, maxConcurrent),
	}
}

func (s *Server) Routes() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /healthz", s.handleHealth)
	mux.HandleFunc("POST /v1/chat", s.handleChat)
	return mux
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{"ok": true})
}

func (s *Server) handleChat(w http.ResponseWriter, r *http.Request) {
	// 限制请求体大小，防止恶意大包
	r.Body = http.MaxBytesReader(w, r.Body, 1<<20)

	var req ChatRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid json: "+err.Error())
		return
	}
	if len(req.Messages) == 0 {
		writeError(w, http.StatusBadRequest, "messages is empty")
		return
	}

	// 参数默认值 + 显式覆盖
	params := infer.Params{
		MaxNewTokens: 64,
		Sampling: sampler.Config{
			Temperature: 0.7,
			TopK:        50,
			TopP:        0.9,
		},
		Seed: time.Now().UnixNano(),
	}
	if req.Temperature != nil {
		params.Sampling.Temperature = *req.Temperature
	}
	if req.TopK != nil {
		params.Sampling.TopK = *req.TopK
	}
	if req.TopP != nil {
		params.Sampling.TopP = *req.TopP
	}
	if req.MaxTokens != nil && *req.MaxTokens > 0 {
		params.MaxNewTokens = *req.MaxTokens
	}

	// 并发限流：排队期间客户端断开就放弃（不泄漏槽位）
	select {
	case s.sem <- struct{}{}:
		defer func() { <-s.sem }()
	case <-r.Context().Done():
		writeError(w, 499, "client gone while queued")
		return
	}

	// 1) 分词（含 chat template）
	ids, err := s.tok.Encode(req.Messages, true)
	if err != nil {
		log.Printf("encode: %v", err)
		writeError(w, http.StatusInternalServerError, "tokenizer failed")
		return
	}

	// 2) 每请求独立 session（独立 KV cache）
	sess, err := s.eng.NewSession()
	if err != nil {
		log.Printf("new session: %v", err)
		writeError(w, http.StatusInternalServerError, "session failed")
		return
	}
	defer sess.Close()

	// 3) 生成；客户端断开时 emit 返回 false 提前停止
	gen, err := infer.Stream(sess, ids, params, func(tok int) bool {
		select {
		case <-r.Context().Done():
			return false
		default:
			return true
		}
	})
	if err != nil {
		// 目前 infer 的错误基本都是输入问题（prompt 太长 / token 越界）
		log.Printf("infer: %v", err)
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}

	// 4) 解码
	text, err := s.tok.Decode(gen)
	if err != nil {
		log.Printf("decode: %v", err)
		writeError(w, http.StatusInternalServerError, "detokenizer failed")
		return
	}

	writeJSON(w, http.StatusOK, ChatResponse{
		Text:             text,
		PromptTokens:     len(ids),
		CompletionTokens: len(gen),
	})
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(v)
}

func writeError(w http.ResponseWriter, code int, msg string) {
	writeJSON(w, code, errorResponse{Error: msg})
}
