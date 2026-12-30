# AIComputeBudget

[![AIComputeBudget project showcase and documented evidence](docs/marketing/project-evidence.jpg)](https://github.com/Saldwais/AIComputeBudget/blob/main/validation/case-studies/smollm2-135m-cpu.md)

**[Explore the documented evidence](https://github.com/Saldwais/AIComputeBudget/blob/main/validation/case-studies/smollm2-135m-cpu.md)** · [View original project artwork](docs/marketing/project-cover.jpg)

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

## Optional measured latency profile (interpolation only)

The default calculator remains unchanged. Raw optimistic and serial estimates can differ considerably from measured decode throughput. If you have real measured repeated decode latencies for an **exact model, runtime and hardware setup**, add a measured profile; matching a profile is a caller assertion, **not** hardware detection or attestation.

```sh
python computebudget.py validation/qwen-cpu-scenario.json \
  --profile validation/qwen-cpu-profile.json \
  --profile-identity validation/qwen-cpu-identity.json \
  --contexts 144 400 784 1400
```

The bundled profile contains an actual Qwen CPU experiment, not measurements on your own machine. Use it to reproduce the report, not predict your hardware. See [measured-profile evaluation](validation/measured-profile-evaluation.md) for the complete baseline comparison, holdouts and limitations. A tighter caller-defined maximum held-out error can suppress interpolated throughput entirely:

```sh
python computebudget.py validation/qwen-cpu-scenario.json \
  --profile validation/qwen-cpu-profile.json \
  --profile-identity validation/qwen-cpu-identity.json \
  --contexts 400 784 1400 --max-profile-error-pct 15
```

Profile JSON schema v1 (see the [real example](validation/qwen-cpu-profile.json)):

- `schema_version`: integer 1; `profile_id`: nonempty string.
- `identity`: exact model artifact SHA-256, runtime/build ID including all execution settings, hardware ID, thread count, GPU layer count, generation length and context convention. Supply the same explicit identity independently in `--profile-identity`; all fields must match. For a different host, model, runtime or execution setup, collect a new profile; identical labels alone cannot prove equivalence.
- `reference_scenario`: all standard calculator fields **except** `context_tokens`; every field must exactly match the requested scenario (numeric equivalence permitted). Refuse mismatches, including batch, device count, precision and raw compute/bandwidth assumptions.
- `anchors`: at least two strictly increasing context-token points with `samples_step_ms` (3–1,000 finite positive measured repeats, in milliseconds **per decode step for the entire batch**, not per output token or whole generation sequence) and a nonempty `source` describing provenance. For batch size 1 this equals per-token latency. Context convention must match the benchmark; a sequence generating multiple tokens is not one static context. Source labels are caller-supplied.
- `validation_points`: at least one point, same schema, strictly inside the anchor range and disjoint from anchors. These values are used only to report observed error; the interpolation is fitted to anchors only. Holdout design/provenance is caller responsibility.

For an exact anchor, return `measured_anchor`; between anchors, linearly interpolate repeat median latency in milliseconds (`interpolated`), then compute `batch * 1000 / median_step_ms` tokens/s. Never extrapolate: `outside_profile_range` yields null latency and throughput. If modeled memory does not fit, `estimated_capacity_insufficient` suppresses throughput. If `--max-profile-error-pct` is supplied and the maximum held-out absolute latency error exceeds it, interpolation returns `heldout_error_exceeds_limit` with null latency and throughput; exact measured anchor values remain available. This optional limit is a caller policy, not a calibrated confidence threshold.

The additional `calibration` object reports anchor range, repeat count and local repeat extrema (interpolated minima/maxima between anchor points), plus observed held-out mean/max absolute percentage latency error and the two **unmodified raw** baseline errors. These extrema are descriptive measurement variation, not prediction intervals, hardware guarantees, or verified uncertainty bounds. The best estimator may vary by workload and load; if the serialized calculation is closer than the interpolation, the report shows that explicitly. The tool never quietly replaces either raw estimate. JSON loading rejects duplicate keys and non-finite constants.

### Optional comparative estimator selection

Add `--select-profile-method` to select one estimator (interpolation, raw serialized, or raw optimistic) using only leave-one-interior-anchor-out mean absolute percentage latency error. Each interior anchor is predicted from its two immediate neighbors, independently of the held-out points. At least three anchors and two separately measured holdouts are required. Ties favor the serialized estimate, then optimistic, then interpolation. The selected estimator must not have greater held-out mean error than either raw baseline; otherwise return `selected_method_fails_holdout_comparison` and no throughput rather than switching after viewing heldouts. A caller's maximum error cap applies to the chosen estimator. Insufficient evidence yields `insufficient_comparative_evidence`. Measured anchors and outside-range/capacity checks are unchanged. In a [new interleaved CPU experiment](validation/interleaved-comparative-evaluation.md) selected interpolation had 5.55% held-out mean and 6.70% maximum latency error, versus 19.59% serialized and 49.42% optimistic mean error. These results apply only to the recorded setup. The optional output identifies a selected raw baseline explicitly, never as a measured latency. All three scores and the pre-holdout selection are retained; no universal accuracy guarantee is implied.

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

65 distinct unittest methods (25 original, 40 calibration-focused): weight precision; KV cache formula; per-device sharding and replication; capacity equality and memory exhaustion; context sweep and monotonicity; compute/bandwidth/network dominance; compute and network timing equations; throughput estimate ordering; single-device and latency-only cases; invalid, nonfinite and oversized inputs; valid and invalid CLI invocations. The original tests use synthetic scenarios. Calibration tests include synthetic controls, true recorded CPU sample regression, strict identity and configuration checks, held-out gating, no extrapolation and raw CLI equivalence. Static recorded-sample tests do not rerun the actual benchmark.

## Memory capacity planning

```sh
python computebudget.py example.json --capacity
```

Finds the largest batch that fits at the supplied context length and, separately, the longest context that fits at the supplied batch. Zero means even one does not fit. Both results use the same memory calculation as the default estimate and are capped at the supported input maximum. This option cannot be combined with context sweeps or latency profiles.

## Latest verification

On December 30, 2026, `python3 -m unittest discover -v`: **69/69 tests passed**. See [verification results](validation/2026-12-30-development.md). Model estimates only; no hardware benchmark was run.
