package tokenizer

import "testing"

func TestEncodeDecode(t *testing.T) {
	c, err := New("", "sidecar.py") // 测试时工作目录就是 tokenizer/
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	ids, err := c.Encode([]Message{{Role: "user", Content: "你好"}}, true)
	if err != nil {
		t.Fatal(err)
	}
	t.Log("ids:", ids, "len:", len(ids))
	if len(ids) < 3 {
		t.Fatalf("ids too short: %v", ids)
	}

	text, err := c.Decode(ids)
	if err != nil {
		t.Fatal(err)
	}
	t.Log("decoded:", text)
	if text == "" {
		t.Fatal("decoded text is empty")
	}
}
