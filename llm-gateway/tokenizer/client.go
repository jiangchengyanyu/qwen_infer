package tokenizer

//这个的目的是把go发来的message调用python进行处理，并且返回id

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"sync"
)

// 默认 Python：必须用装了 transformers 的 vllm 环境
const defaultPython = "/data/mahao/miniconda3/envs/vllm/bin/python3"


type Message struct {
    Role    string `json:"role"`
    Content string `json:"content"`
}

type Client struct {
    cmd *exec.Cmd
    in  io.WriteCloser
    out *bufio.Reader
    mu  sync.Mutex   // 关键：一问一答必须串行
}

type request struct {
	Op                  string    `json:"op"`
	Messages            []Message `json:"messages,omitempty"`
	AddGenerationPrompt bool      `json:"add_generation_prompt"`
	IDs                 []int     `json:"ids,omitempty"`
}

type response struct {
	IDs   []int  `json:"ids"`
	Text  string `json:"text"`
	OK    bool   `json:"ok"`
	Error string `json:"error"`
}




func New(pyPath, scriptPath string) (*Client, error) {
    if pyPath==""{
        pyPath=os.Getenv("SIDECAR_PYTHON")
    }
    if pyPath==""{
        pyPath=defaultPython
    }

    cmd := exec.Command(pyPath,"-u",scriptPath)

    cmd.Stderr=os.Stderr

    //获得输入输出管道
    stdin,err:=cmd.StdinPipe()
    if err != nil {
		return nil, fmt.Errorf("sidecar stdin: %w", err)
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, fmt.Errorf("sidecar stdout: %w", err)
	}
	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("start sidecar: %w", err)
	}

    c:=&Client{cmd:cmd,in:stdin,out:bufio.NewReader(stdout)}

    if err := c.ping(); err != nil {
		c.Close()
		return nil, fmt.Errorf("sidecar not ready: %w", err)
	}
	return c, nil

}

func (c *Client) call(req request) (response, error){
    c.mu.Lock()

    defer c.mu.Unlock()

    //将请求转化为json
    data,err:=json.Marshal(req)
    if err != nil {
		return response{}, err
	}
	data = append(data, '\n')

    //将数据写入输入管道
    if _,err:=c.in.Write(data);err!=nil{
        return response{},fmt.Errorf("write sidecar: %w", err)
    }

    line, err := c.out.ReadString('\n')
	if err != nil {
		return response{}, fmt.Errorf("read sidecar: %w", err)
	}

    var resp response
	if err := json.Unmarshal([]byte(line), &resp); err != nil {
		return response{}, fmt.Errorf("bad sidecar response %q: %w", line, err)
	}
	if resp.Error != "" {
		return response{}, errors.New(resp.Error)
	}
	return resp, nil
}

//把对话消息编码成token ids
func (c *Client) Encode(msgs []Message, addGenPrompt bool) ([]int, error) {
	resp, err := c.call(request{
		Op:                  "encode",
		Messages:            msgs,
		AddGenerationPrompt: addGenPrompt,
	})
	if err != nil {
		return nil, err
	}
	if len(resp.IDs) == 0 {
		return nil, errors.New("empty ids from sidecar")
	}
	return resp.IDs, nil
}
// Decode token ids 解码成文本
func (c *Client) Decode(ids []int) (string, error) {
	resp, err := c.call(request{Op: "decode", IDs: ids})
	if err != nil {
		return "", err
	}
	return resp.Text, nil
}

func (c *Client) ping() error {
	_, err := c.call(request{Op: "ping"})
	return err
}

// Close 关闭 sidecar
func (c *Client) Close() error {
	if c.in != nil {
		c.in.Close() // 关闭 stdin → Python 的 for line in sys.stdin 退出
	}
	if c.cmd != nil {
		return c.cmd.Wait()
	}
	return nil
}

