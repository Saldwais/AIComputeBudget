# SmolLM2-135M-Instruct: measured CPU decode case

Fresh case study using a real external model, different from the previously documented Qwen experiment. AIComputeBudget Basic commit `09c5a8a5a8c3bb879c9f25bd9d0f550b5b1b821e` (`computebudget.py` SHA256 `e2bf9cca866e0b40c2383314b4a6920a03ce8239cd6a5c859973e82aff8d40ec`, verified against pinned public file). No paid GPU or API.

## Model, measurements and limitations

- [Hugging Face SmolLM2-135M-Instruct configuration](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/blob/main/config.json): 30 layers, hidden width 576, 9 attention heads and 3 KV heads, head dimension 64.
- [GGUF quantization by bartowski](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/tree/09816acd5d99df7be770d85ea30822623dab342c), Q4_K_M, downloaded 105,454,432 bytes, SHA256 `2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d`. Benchmark metadata reports 134,515,008 parameters and 103,668,480 model bytes; reported bytes/parameter used as weight-storage proxy.
- Actual [llama.cpp b6000](https://github.com/ggml-org/llama.cpp/releases/tag/b6000), build `4762ad73`, on AMD EPYC 9V74 shared cloud CPU, 1 thread, CPU only, zero GPU layers, F16 K/V, 32 generated tokens per run, batch=2048 and ubatch=512 runtime settings with 1 sequence, no flash attention. 15 measurements between 04:33:09–04:33:36 UTC, 2026-12-27.
- Depths 64/320/640 anchors, 160/480 holdouts, chosen before collecting samples. One command benchmarks depths sequentially with three repeats per depth; not interleaved. Context uses depth+16 token midpoint proxy. Convert generation-wide nanoseconds to per-step ms by dividing by 32,000,000.
- Raw equations use prior CPU microbenchmark proxies from the Qwen report (0.0803537058 TFLOP/s, 18.343481 GB/s), not freshly measured or independently attributed to this experiment; 1 GiB capacity is a scenario budget not physical memory measurement, and unmeasured workspace/reserve excluded. Grouped-query attention and quantization overhead are simplified. Raw baseline error is conditional on this supplied scenario. Shared host variation and small samples limit generalization.

## Results (actual CLI, exit 0)

| Held-out depth / context proxy | Measured median ms/token | Observed median tok/s | Interpolated ms | Absolute latency error | Raw serial error | Raw optimistic error |
|---:|---:|---:|---:|---:|---:|---:|
| 160 / 176 | 21.74364 | 45.9905 | 23.32322 | 7.26% | 57.36% | 72.99% |
| 480 / 496 | 25.85715 | 38.6740 | 27.41108 | 6.01% | 62.24% | 75.73% |
| Mean absolute error | | | | **6.64%** | **59.80%** | **74.36%** |

Fit-only anchor selection mean absolute errors: interpolation 3.44%, serial 61.75%, optimistic 75.59%. The selected method passed independent held-out comparison. A request at context 1400 was refused as `outside_profile_range`. This validates the measurement-assisted estimator for this specific setup, not acceleration, universal accuracy or a measured memory budget.

## Reproduce

Collect fresh measurements on a CPU system with the model and llama.cpp above:

```sh
llama-bench -m SmolLM2-135M-Instruct-Q4_K_M.gguf -p 0 -n 32 -d 64,160,320,480,640 -r 3 -t 1 -ngl 0 -o json
```

Recorded wall-clock nanoseconds for 32 generated tokens (five depths, three repeats):
```json
{"64":[616972320,982721407,716352509],"160":[693504749,852069704,695796523],"320":[796327313,1014378492,679046402],"480":[911688196,827428650,610039970],"640":[1062996958,957981714,706476011]}
```

To replay exact CLI calculation, save the following as `scenario.json` and `profile.json` respectively, then create identity from the profile.

```json
{
  "parameters": 134515008,
  "layers": 30,
  "kv_heads": 3,
  "head_dim": 64,
  "weight_bits": 6.165466978970852,
  "kv_bits": 16,
  "batch": 1,
  "context_tokens": 80,
  "devices": 1,
  "memory_gib_per_device": 1,
  "reserved_gib_per_device": 0,
  "extra_workspace_gib_per_device": 0,
  "device_tflops": 0.08035370580193364,
  "device_bandwidth_gb_s": 18.343480988338104,
  "efficiency": 1,
  "collective_bytes_per_step": 0,
  "network_gb_s": 1,
  "collective_latency_us": 0,
  "collectives_per_step": 0,
  "kv_sharded": true
}
```

```json
{
  "schema_version": 1,
  "profile_id": "smollm2-135m-cpu-case-2026-12-27",
  "identity": {
    "model_sha256": "2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d",
    "runtime_id": "llama.cpp b6000 4762ad73 CPU-only K/V=f16 batch=2048 ubatch=512 no flash attention 1 sequence",
    "hardware_id": "AMD EPYC 9V74 shared cloud CPU session 2026-12-27T04:33 UTC",
    "threads": 1,
    "gpu_layers": 0,
    "generation_tokens": 32,
    "context_convention": "prefilled depth plus 16-token midpoint proxy; whole generation wall time / 32"
  },
  "reference_scenario": {
    "parameters": 134515008,
    "layers": 30,
    "kv_heads": 3,
    "head_dim": 64,
    "weight_bits": 6.165466978970852,
    "kv_bits": 16,
    "batch": 1,
    "devices": 1,
    "memory_gib_per_device": 1,
    "reserved_gib_per_device": 0,
    "extra_workspace_gib_per_device": 0,
    "device_tflops": 0.08035370580193364,
    "device_bandwidth_gb_s": 18.343480988338104,
    "efficiency": 1,
    "collective_bytes_per_step": 0,
    "network_gb_s": 1,
    "collective_latency_us": 0,
    "collectives_per_step": 0,
    "kv_sharded": true
  },
  "anchors": [
    {
      "context_tokens": 80,
      "samples_step_ms": [
        19.280385,
        30.71004396875,
        22.38601590625
      ],
      "source": "llama-bench Dec 27 2026 04:33 UTC depth 64"
    },
    {
      "context_tokens": 336,
      "samples_step_ms": [
        24.88522853125,
        31.699327875,
        21.2202000625
      ],
      "source": "llama-bench Dec 27 2026 04:33 UTC depth 320"
    },
    {
      "context_tokens": 656,
      "samples_step_ms": [
        33.2186549375,
        29.9369285625,
        22.07737534375
      ],
      "source": "llama-bench Dec 27 2026 04:33 UTC depth 640"
    }
  ],
  "validation_points": [
    {
      "context_tokens": 176,
      "samples_step_ms": [
        21.67202340625,
        26.62717825,
        21.74364134375
      ],
      "source": "llama-bench Dec 27 2026 04:33 UTC depth 160"
    },
    {
      "context_tokens": 496,
      "samples_step_ms": [
        28.490256125,
        25.8571453125,
        19.0637490625
      ],
      "source": "llama-bench Dec 27 2026 04:33 UTC depth 480"
    }
  ]
}
```

```sh
python -c 'import json; print(json.dumps(json.load(open("profile.json"))["identity"]))' > identity.json
python computebudget.py scenario.json --profile profile.json --profile-identity identity.json --select-profile-method --contexts 176 496 1400
```

The profile is read-only evidence of these runs. New measurements are not guaranteed to reproduce these values.
