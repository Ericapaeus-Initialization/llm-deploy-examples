# GLM-5.3-Flash NVFP4 / 8 × RTX PRO 6000D — vLLM v0.35.0 试跑（未实测）

基于 [glm-5.3-flash-nvfp4-pro6000d](../glm-5.3-flash-nvfp4-pro6000d/compose.yml) 的现行参数，
升级到固定版本 `vllm/vllm-openai:v0.35.0` 并加入针对排队和前缀缓存的几项调整。
端口、模型路径、TP8、`max-num-seqs`、`max-num-batched-tokens`、MTP3 均与原配置一致，
便于对照。同一台机器上先停掉原配置再启动本配置（GPU 与 10669 端口相同）。

## 启动报错 `different quantization schemes ... in_proj_qkvbfg_a`（已知问题）

v0.35.0 加载该检查点时，所有 rank 会在 `layers.0.self_attn.in_proj_qkvbfg_a` 抛出
`ValueError: Found different quantization schemes for the shards`。
原因（vllm-project/vllm#72940）：检查点 `quantization_config.ignore` 把遗忘门写成
`...self_attn.forget_gate.f_a_proj`，而 vLLM 和张量名是 `...self_attn.f_a_proj`，
融合投影的 f_a 分片因此没被忽略，和其余分片的量化方案不一致。v0.34.0 没有这个问题。

绕过方案：用 `make_config.py` 给 `ignore` 补上扁平写法，生成补丁版 `config.json`，
由 compose 覆盖挂载到 `/model/config.json`，模型目录不改动。报告人已验证可启动并正常调用
`glm47` 工具。上游修复是 #73061，截至 2026-12-11 尚未合并，合并并发布后可去掉这一步。

```bash
python3 make_config.py /data/models/GLM-5.3-Flash-NVFP4 config.json
```

必须在 `docker compose up -d` 之前生成；否则 Docker 会把不存在的 `./config.json` 创建成目录。

## 已知性能回退风险（待实测）

#72940 同一报告人在 GB300（TP=1）上对比：同样参数下，5 并发 × 1000 token 的聚合吞吐从
约 1210 tok/s 降到约 815 tok/s（约 -33%），MTP 平均接受长度从 3.0–3.4 降到 2.8–3.1；
单请求基本持平。原因未定位，上游尚未回复，且这不是 PRO 6000D 上的数据。
升级后需要用同样流量对比 v0.34.0，不要只看启动成功。

## 为什么升到 v0.35.0

v0.34.0 缺少 #67717 和 #70068 两个修复，GLM-5.3-Flash + MTP + 前缀缓存可能静默输出
`locklock…` 并让共享该前缀的重试一直复现（vllm-project/vllm#69154）。两个修复都已包含在
v0.35.0。该 issue 的环境是 B200 + FP8，没有 PRO 6000D 的报告。

## 与原配置的差异

| 项 | 原配置 | 本配置 | 理由 |
|---|---|---|---|
| 镜像 | `v0.34.0` | `v0.35.0` | 见上；默认镜像改为 Python 3.14、CUDA 13.2.1 |
| 编译缓存卷 | `compile_cache` | `compile_cache_v035` | 避免复用旧版本的编译产物 |
| `--long-prefill-token-threshold` | 未设置 | `4096` | 限制单个请求每步的 prefill token，减轻长 prompt 占满 16384 预算造成的排队 |
| `--long-prefill-token-threshold-adaptive` | 未设置 | 开启 | 请求少时把上限抬到公平份额，不拖慢单个长请求 |
| `--enable-prompt-tokens-details` | 未设置 | 开启 | usage 中返回 `cached_tokens`，便于核对命中 |
| 健康检查 | 带占位 Authorization 头 | 不带 | `/health` 无需鉴权 |
| autoheal 标签 | `glm53-flash-nvfp4-autoheal` | `glm53-flash-nvfp4-v035-autoheal` | 避免与原配置互相干扰 |

沿用原配置的 `--prefix-match-unit 64`；不使用 `--enable-mamba-shared-prefix-checkpoint`
（需要单位小于 64，且待合并的 #70254 会拒绝非 64 倍数的单位）。

## 评估后没有加入的 v0.35.0 特性

- `--enable-dbo`：v0.35.0 配置校验会把混合模型（`model_config.is_hybrid`）列为 DBO 不支持项，
  GLM-5.3-Flash 是线性注意力 + 稀疏注意力的混合结构，预计无法使用。
- `--async-scheduling-depth`：默认 2，官方说明只在主机往返比 GPU 步更长时才有收益（如跨节点小批量解码）。
- `latency_specialized`、Hopper 融合 all-reduce、`flashinfer_nvlink_one_sided`：分别面向 GB300、H100、NVLink，
  不适用 PCIe 的 PRO 6000D。
- HiSparse（GLM-5.3-Flash 支持）：KV 使用率峰值约 37%，当前不是 KV 容量问题。

## 启动与验证

```bash
cp ../glm-5.3-flash-nvfp4-pro6000d/.env .env   # 需含 VLLM_API_KEY
python3 make_config.py /data/models/GLM-5.3-Flash-NVFP4 config.json
# 先在 ../glm-5.3-flash-nvfp4-pro6000d 里执行 docker compose down
docker compose up -d
docker compose logs -f | grep -E "Model loading took|Available KV cache memory|prefix|long.prefill|ERROR"
```

对照原配置的指标：

- `histogram_quantile(0.99, sum by (le) (rate(vllm:request_queue_time_seconds_bucket[5m])))`
- `histogram_quantile(0.99, sum by (le) (rate(vllm:time_to_first_token_seconds_bucket[5m])))`
- `sum(rate(vllm:prompt_tokens_by_source_total{source="local_cache_hit"}[5m])) / sum(rate(vllm:prompt_tokens_total[5m]))`
- MTP 接受率 `rate(vllm:spec_decode_num_accepted_tokens_total[1m]) / rate(vllm:spec_decode_num_draft_tokens_total[1m])`，
  连续 1 分钟低于 0.1 视为异常，需要重启并清空缓存（#69154 的告警思路）。

## 回退

- 启动报 `prefix-match-unit` 对齐错误：去掉该参数，不要改成其他数值。
- 启动 OOM：把 `--max-num-batched-tokens` 降到 8192，或把 `--gpu-memory-utilization` 降到 0.92。
- 排队或 TTFT 变差：去掉 `--long-prefill-token-threshold*` 两项。
