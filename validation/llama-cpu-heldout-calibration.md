# Independent CPU engine check and held-out calibration experiment

Executed 2026-12-27 UTC. Follow-up to the [TinyStories custom NumPy decode report](pretrained-cpu-decode.md). This is a real CPU benchmark using an established inference engine, not a new production speed predictor. **No changes to calculator implementation or rating.**

## Pinned setup

- [llama.cpp b6000](https://github.com/ggml-org/llama.cpp/releases/tag/b6000), build commit `4762ad73`; Linux CPU binary archive SHA-256 `66244356dd242ae3a2510929ec4a840db65a3f9e7ad712918dbf02a266badfa5`.
- [Qwen2.5-0.5B-Instruct-GGUF revision](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67), `qwen2.5-0.5b-instruct-q4_k_m.gguf`, SHA-256 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`. Runtime reported 630,167,424 parameters, 485,452,288 tensor-storage bytes, 24 layers, 2 KV heads with head dimension 64, F16 K/V.
- [AIComputeBudget pinned source](https://github.com/Saldwais/AIComputeBudget/blob/9be84ded3997d3d2efa0b4bd86fb2dcd0b14865b/computebudget.py), SHA-256 `bcc6bdd40efd444daa26fab17366bff4b946542de33c52f6e3a888163b1db1d7`.
- Shared AMD EPYC 9V74 CPU, one inference thread, zero GPU layers, batch 1 sequence, fixed 32 generated tokens after the declared prefilled depth, five repetitions. `llama-bench` measures a traversal of 32 tokens, not exactly the same static context at every decode step.
- **Frozen before running:** fit at depth 128 and 512; hold out 256 (interpolation) and 1024 (extrapolation). No paid GPU or API, no network inference. The raw calculator scenario was fixed from independently measured FP32 microbenchmarks (not fitted to observed decode times). Post-benchmark microbenchmarks: 0.0803537 TFLOP/s and 18.343481 GB/s effective input-byte rate. These are approximate one-thread workload rates, not quantized kernels, memory-bus bandwidth, or machine specifications.
- Used model tensor storage / parameters × 8 = 6.16283571 effective storage bits and approximate midpoint context depth + 16. Storage derived from the runtime is **not a new validation of weight memory**; whole-process memory and real KV allocation were not measured. One hypothetical 1 GiB capacity and no reserve/workspace are only used for the arithmetic. Efficiency 1, no network/collectives.

## Observations

Median decode latency from five individual 32-token duration samples, expressed per token. The raw ideal and serial columns are the actual unchanged AIComputeBudget CLI results. Errors below are absolute latency error relative to measured latency.

| Depth | Status | Actual median tok/s | Measured ms/token | Raw ideal ms | Raw latency error | Serial ms | Serial latency error |
|---:|---|---:|---:|---:|---:|---:|---:|
| 128 | fit | 27.6900 | 36.1141 | 26.5610 | 26.45% | 42.2679 | 17.04% |
| 256 | held out, interpolation | 25.7128 | 38.8912 | 26.6468 | 31.48% | 42.3732 | 8.95% |
| 512 | fit | 24.4696 | 40.8670 | 26.8183 | 34.38% | 42.5838 | 4.20% |
| 1024 | held out, extrapolation | 22.6766 | 44.0983 | 27.1612 | 38.41% | 43.0051 | 2.48% |

The raw ideal path overpredicts throughput in all four cases. The existing serialized estimate is closer at all four depths here, but this is one host/runtime/model and cannot establish that serialized estimates generally match measured inference.

### Calibration diagnostic, no implementation changes

Fit only the 128 and 512 observations: mean additive residual (11.800900 ms), mean observed/raw latency ratio (1.441757), and a two-point linear residual (8.054511 + 0.01170747 × depth ms). Apply each unchanged to the held-out points:

| Held-out depth | Uncalibrated ideal error | Flat residual | Global factor | Linear context residual | Existing serial |
|---:|---:|---:|---:|---:|---:|
| 256 | 31.48% | **1.14%** | 1.22% | 3.07% | 8.95% |
| 1024 | 38.41% | 11.65% | 11.20% | 7.04% | **2.48%** |

**Decision:** No universal correction or new default. The context-residual line does not beat the flat baseline on both held-out depths, and the existing serial calculation wins at the extrapolated depth. A calibration feature, if built later, should require a hardware/model/runtime-specific profile, held-out validation and an explicit out-of-range warning. The original NumPy result was on a different runtime and cannot be pooled as the same prediction task. No cooling, network or GPU performance validated.

## Reproduce and inspect raw timings

Download the public pinned runtime and model as in [AgentBoss's local-model validation](https://github.com/Saldwais/AgentBoss/blob/main/validation/local-model.md); verify the hashes above. In a fresh directory with the binary and model:

```sh
llama-bench -m model.gguf -ngl 0 -t 1 -p 0 -n 32 -d 128,256,512,1024 -r 5 -o json > measurements.json
sha256sum measurements.json
```

Actual run's JSON SHA-256: `02835edb85fe0ab835b18bc7623708158f731593244e2da5dcb8cf988af73a03`. The exact recorded sample durations (nanoseconds for 32 tokens; source result `samples_ns`):

```json
{
  "128": [1155651108,1110328588,1261501740,1272946487,1132905064],
  "256": [1297661781,1244517275,1100686982,1183439410,1326622566],
  "512": [1298671427,1376577319,1307743999,1325361714,1224620336],
  "1024": [1625999104,1340018193,1585811690,1411145993,1278102995]
}
```

Independent microbenchmark method: single-thread NumPy FP32 square 512×512 matrix multiplication (median of 8 after one warmup, (2×512^3) FLOPs per operation), and `np.sum` over 16,777,216 FP32 values (64 MiB, median of 8 after one warmup, array bytes / elapsed seconds). Original medians produced the estimates above. Pin `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` for this microbenchmark. These rates vary with machine load.

Example exact calculator input for depth 128; for other depths set `context_tokens` to depth + 16. Invoke `python computebudget.py input.json` on the pinned source.

```json
{"parameters":630167424,"layers":24,"kv_heads":2,"head_dim":64,"weight_bits":6.162835710149308,"kv_bits":16,"batch":1,"context_tokens":144,"devices":1,"memory_gib_per_device":1,"reserved_gib_per_device":0,"extra_workspace_gib_per_device":0,"device_tflops":0.08035370580193364,"device_bandwidth_gb_s":18.343480988338104,"efficiency":1,"collective_bytes_per_step":0,"network_gb_s":1,"collective_latency_us":0,"collectives_per_step":0,"kv_sharded":true}
```

Compute observed per-token latency as the median duration divided by 32 and by 1,000,000. For each estimator (raw, serial, residuals), report `100 * abs(predicted_ms - observed_ms) / observed_ms`. Fit the three calibration formulas using only the two predeclared training depths, then predict the other two. The results document a small experiment, not a generalized hardware prediction.
