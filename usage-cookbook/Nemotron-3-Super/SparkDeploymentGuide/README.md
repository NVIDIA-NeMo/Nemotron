# Nemotron 3 Super — DGX Spark Deployment Guide

DGX Spark ships a single Grace-Blackwell GPU with 128 GB of unified memory. This guide covers serving Nemotron 3 Super on a single DGX Spark using vLLM and TensorRT-LLM.

## Architecture Refresher

Three properties of Nemotron 3 Super that directly affect inference configuration:

**LatentMoE** — Expert computation happens in a compressed latent dimension (`d=4096 → ℓ=1024`). All-to-all routing traffic is reduced ~4× vs a standard MoE. On a single-GPU system like DGX Spark, expert parallelism is not applicable — set `--tensor-parallel-size 1`.

**MTP (Multi-Token Prediction)** — The NVFP4 checkpoint includes an MTP layer. The vLLM command below uses the separate MTPv2 head, which adds a 5.9 GB download on first use. [Model card for DGX Spark](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4/blob/ff433f5493e25d631c9f12b5d55c674229923d02/README.md#vllm-on-dgx-spark)

**Mamba-2 Hybrid** — SSM state cache (`mamba_ssm_cache`) is distinct from the KV cache. The NVFP4 vLLM command uses `float16`. The TensorRT-LLM recipe below enables stochastic rounding with its `float16` state cache.

---

## Reasoning Parser

Download the vLLM plugin in the directory where you will run Docker. The TensorRT-LLM section configures its own parser.

```bash
wget https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4/raw/ff433f5493e25d631c9f12b5d55c674229923d02/super_v3_reasoning_parser.py
```

---

## vLLM

### Image

```
vllm/vllm-openai:v0.27.1
```

### Serve Command

```bash
docker run --rm -it --gpus all \
  -e VLLM_NVFP4_GEMM_BACKEND=marlin \
  -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
  -e VLLM_FLASHINFER_ALLREDUCE_BACKEND=trtllm \
  -e VLLM_USE_FLASHINFER_MOE_FP4=0 \
  -e HF_TOKEN=$HF_TOKEN \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -v $(pwd)/super_v3_reasoning_parser.py:/app/super_v3_reasoning_parser.py \
  -p 8000:8000 \
  vllm/vllm-openai:v0.27.1 \
    --model nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 \
    --served-model-name nvidia/nemotron-3-super \
    --host 0.0.0.0 \
    --port 8000 \
    --async-scheduling \
    --dtype auto \
    --kv-cache-dtype fp8 \
    --tensor-parallel-size 1 \
    --pipeline-parallel-size 1 \
    --data-parallel-size 1 \
    --trust-remote-code \
    --gpu-memory-utilization 0.73 \
    --enable-chunked-prefill \
    --max-num-seqs 4 \
    --max-model-len 1000000 \
    --moe-backend marlin \
    --mamba_ssm_cache_dtype float16 \
    --quantization fp4 \
    --speculative_config '{"method":"mtp","num_speculative_tokens":3,"model":"nvidia/Nemotron-3-Super-120B-A12B-BF16-MTPv2","moe_backend":"triton"}' \
    --reasoning-parser-plugin /app/super_v3_reasoning_parser.py \
    --reasoning-parser super_v3 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder
```

### Check the chat endpoint

Once vLLM reports `Application startup complete`, check the model ID and send a direct greeting before configuring a client. Existing clients using `nemotron-3-super` can keep that ID by setting `--served-model-name nemotron-3-super` in the command above.

```bash
curl -fsS http://localhost:8000/v1/models
curl -fsS http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nvidia/nemotron-3-super","messages":[{"role":"user","content":"hi"}],"max_tokens":256,"temperature":1.0,"top_p":0.95}'
```

The final answer is in `choices[0].message.content`. When the model thinks, the parser returns that text in a separate `reasoning` field. Set `"stream":true` to receive the corresponding `delta` fields as server-sent events.

### Env Vars

| Variable | Value | Notes |
|---|---|---|
| `VLLM_NVFP4_GEMM_BACKEND` | `marlin` | Included in the model-card command. v0.27.1 reported this variable as unknown and selected FlashInfer CUTLASS for NVFP4 linear layers. The MoE backend is set explicitly below. |
| `VLLM_ALLOW_LONG_MAX_MODEL_LEN` | `1` | Required to allow `--max-model-len 1000000` on a single GPU. |
| `VLLM_FLASHINFER_ALLREDUCE_BACKEND` | `trtllm` | Fixes allreduce on single-GPU topology. Fixed upstream in [#35793](https://github.com/vllm-project/vllm/pull/35793). |
| `VLLM_USE_FLASHINFER_MOE_FP4` | `0` | Included in the model-card command. v0.27.1 reported this variable as unknown and selected the Marlin backend requested by `--moe-backend marlin`. |

### Key Flag Rationale

| Flag | Value | Rationale |
|---|---|---|
| `--kv-cache-dtype fp8` | FP8 KV cache | Reduces memory footprint to fit 1M context in 128 GB unified memory. |
| `--gpu-memory-utilization` | 0.73 | Starting value tested on one idle 128 GB Spark. At `0.73`, vLLM budgeted 11.03 GiB for KV cache and the minimum host available memory was 19.04 GiB through four short chat requests. At `0.90`, it budgeted 29.57 GiB and available memory fell to 6.87 GiB during startup. Adjust for other processes and your workload. |
| `--max-num-seqs 4` | 4 | Conservative concurrency for single-GPU memory headroom. |
| `--max-model-len 1000000` | 1M tokens | Full context window. Requires `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`. |
| `--moe-backend marlin` | Marlin | Marlin MoE backend for single-GPU NVFP4 inference. |
| `--quantization fp4` | FP4 | NVFP4 quantized checkpoint. |
| `--speculative_config` | MTP, 3 draft tokens | Uses the model card's BF16 MTPv2 head with the Triton MoE backend for the speculative path. |
| `--async-scheduling` | — | Enables async scheduling for improved single-GPU throughput. |

---

## TensorRT-LLM

### Image

```bash
docker pull nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc9
```

### Config — NVFP4, 1× DGX Spark

**`extra-llm-api-config.yml`**

```yaml
kv_cache_config:
  dtype: fp8
  enable_block_reuse: false
  free_gpu_memory_fraction: 0.9
  mamba_ssm_cache_dtype: float16
  mamba_ssm_stochastic_rounding: true
  mamba_ssm_philox_rounds: 5
moe_config:
   backend: CUTLASS
cuda_graph_config:
    enable_padding: true
    max_batch_size: 8
enable_attention_dp: false
enable_chunked_prefill: true
stream_interval: 1
print_iter_log: true
speculative_config:
  decoding_type: MTP
  num_nextn_predict_layers: 3
  allow_advanced_sampling: true
```

**Serve command**

```bash
TLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
trtllm-serve <nvfp4_ckpt> \
  --host 0.0.0.0 \
  --port 8123 \
  --max_batch_size 8 \
  --tp_size 1 --ep_size 1 \
  --max_num_tokens 8192 \
  --trust_remote_code \
  --reasoning_parser nano-v3 \
  --tool_parser qwen3_coder \
  --extra_llm_api_options extra-llm-api-config.yml \
  --max_seq_len 1048576
```

### Config Rationale

| Setting | Rationale |
|---|---|
| `kv_cache_config.dtype: fp8` | FP8 KV cache to maximize context length in 128 GB unified memory. |
| `mamba_ssm_cache_dtype: float16` | FP16 SSM cache with stochastic rounding — trades negligible accuracy for significant memory savings on a single GPU. |
| `mamba_ssm_stochastic_rounding: true` | Compensates for FP16 SSM cache precision loss via stochastic rounding with 5 Philox rounds. |
| `enable_block_reuse: false` | Mamba recurrent state is not prefix-cacheable; block reuse has no benefit. |
| `free_gpu_memory_fraction: 0.9` | Aggressive — single-GPU has no inter-GPU communication overhead. |
| `moe_config.backend: CUTLASS` | CUTLASS MoE backend for single-GPU NVFP4. |
| `max_batch_size: 8` | Conservative for single-GPU memory. |
| `num_nextn_predict_layers: 3` | MTP with 3 speculative draft steps. |
| `max_seq_len: 1048576` | Full 1M token context window. |

---

## Contributors

The configurations in this document were created by Izzy Putterman, Nave Assaf, Joyjit Daw, and many other talented NVIDIA engineers.
