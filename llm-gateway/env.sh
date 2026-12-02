# Go 环境（根分区已满，所有缓存必须放 /data）
export PATH=/data/mahao/go/bin:$PATH
export GOPATH=/data/mahao/go-workspace
export GOCACHE=/data/mahao/go-cache
export TMPDIR=/data/mahao/tmp
export GOPROXY=https://goproxy.cn,direct

# libqwen2.so 所在目录（cgo 链接 + 运行时查找）
export QWEN2_LIB_DIR=/data/mahao/model-infer/forward/build
export QWEN2_BIN=/data/mahao/model-infer/model/qwen2_0.5b_fp32.bin
