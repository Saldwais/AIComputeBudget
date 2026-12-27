# AIComputeBudget

[![CI](https://github.com/Saldwais/AIComputeBudget/actions/workflows/ci.yml/badge.svg)](https://github.com/Saldwais/AIComputeBudget/actions/workflows/ci.yml)

A dependency-free planning calculator for the AI inference memory/compute/network gap. Estimate dense decoder weight and KV memory, capacity/headroom, approximate decode phase times and the modeled dominant bottleneck, and sweep context lengths.

## Try it

Python 3.10 or later.

```sh
python computebudget.py example.json
python computebudget.py example.json --contexts 2048 4096 8192 131072
python -m unittest discover -v
```

The synthetic example is a 7B-parameter decoder, 16-bit weights/KV cache, 8 concurrent sequences, 4,096 tokens, and two hypothetical accelerators. The model reports 13.04 GiB total weights, 4 GiB KV, 9.52 GiB required per device including explicit workspace, 22 GiB usable per device, a modeled memory-bandwidth bottleneck, and optimistic vs serialized arithmetic throughput estimates of approximately 262 and 248 tokens/s. These are **not hardware benchmark results**.

## Input units and assumptions

Copy the sample JSON and supply your own parameter count, layers, KV heads, head dimension, precision in bits, batch, context length, device count, per-device memory capacity/reservation/workspace (GiB), compute (decimal TFLOP/s), bandwidth (decimal GB/s), and efficiency factor. Weight tensors are perfectly balanced across devices. KV cache can be sharded evenly or fully replicated. Specify collective traffic in **aggregate critical-path bytes per decode step per device**, effective network GB/s, per-collective latency in microseconds, and count per step. A single device must specify no collectives. Inputs are checked for valid ranges and finite values.

## Equations

- Weight bytes = parameters × weight bits / 8.
- KV bytes = 2 × layers × KV heads × head dimension × batch × context × KV bits / 8.
- Per-device required memory = sharded weights + sharded or replicated KV + explicit workspace. GiB = 2^30 bytes.
- Approximate FLOP/decode step = 2 × parameters × batch + 4 × layers × KV heads × head dimension × batch × context (query heads assumed equal to KV heads).
- Compute time = FLOPs / aggregate effective compute rate.
- Memory time = per-device weight + KV bytes / effective device bandwidth (one sweep per modeled decode step).
- Network time = supplied critical-path collective bytes / effective bandwidth + collective count × latency.
- Optimistic time = max of these three phase estimates; serialized time = sum. Throughput = batch / time, omitted when required memory exceeds usable capacity.

## Limitations

This is an intentionally simplified decode calculator, not a benchmark, guaranteed latency/throughput bound on real systems, transformer training analysis, scheduler, or auto-optimizer. Neglects prefill, allocator details, quantization metadata, CPU/offload, MoE, cache reuse, kernel fusion, token heterogeneity, grouped-query attention with more query than KV heads, paging, nonuniform tensor partitioning, collective topology/contention and many implementation details. Both model timings are estimates; neither is necessarily a bound on observed performance. Supply measured throughput and memory values before making resource decisions. No external API, network access, model download or GPUs required.

MIT • Saleh Aldwais, Ph.D.

## QA coverage

25 distinct unittest methods: weight precision; KV cache formula; per-device sharding and replication; capacity equality and memory exhaustion; context sweep and monotonicity; compute/bandwidth/network dominance; compute and network timing equations; throughput estimate ordering; single-device and latency-only cases; invalid, nonfinite and oversized inputs; valid and invalid CLI invocations. Synthetic scenarios only.
