# Measured profile upgrade: fresh held-out CPU evaluation

Executed 2026-12-27 UTC. This validates the new optional interpolation and refusal workflow, not a universal speed correction. **Original raw estimates are unchanged.** No API, paid GPU, model training or additional cloud purchase.

## Frozen protocol and data lineage

Use previous [real llama.cpp CPU benchmark](llama-cpu-heldout-calibration.md) depths **128, 512, 1024** as measured anchors. The prior 256 result is not used at all here. Before running the new experiment, freeze the algorithm: interpolate median latency linearly between adjacent anchors with **no extrapolation**; hold out new depths **384 and 768**. Do not use their timing results for fitting. Measure each with 5 repeats of 32 generated tokens. Compare with both existing raw planning equations. No post-holdout retuning or estimator selection.

- Same already-downloaded [Qwen2.5-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67), SHA-256 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`.
- [llama.cpp b6000](https://github.com/ggml-org/llama.cpp/releases/tag/b6000), build 4762ad73, CPU-only one thread, zero GPU layers, F16 key/value cache, one sequence, AMD EPYC 9V74 shared CPU host. Shared-host load can differ between runs; an important limitation of this older-anchor/new-holdout test. CPU microbench scenario (same as previous report, not refitted): 0.0803537058 TFLOP/s, 18.343481 GB/s effective input-byte rate; effective storage 6.16283571 bits per parameter. These are not whole-system memory or bus measurements. Full exact identity and scenario in the example JSON files.
- `context_tokens` uses prefilled depth + 16-token midpoint proxy consistently, because 32 generated tokens traverse a range of contexts. Recorded durations (`samples_ns`) are whole 32-token runs. Divide by 32 and 1,000,000 to obtain milliseconds per decode step (one token here).
- Prior timing JSON SHA-256 `02835edb85fe0ab835b18bc7623708158f731593244e2da5dcb8cf988af73a03`. New timing JSON SHA-256 `f0c4244fc943d31b2725a12e1ad31a829526c9c6f69ba94f2407f543edbe6e07`. The actual repeat measurements, source labels and identity are preserved in [qwen-cpu-profile.json](qwen-cpu-profile.json). All 15 anchor repeats are older observed runs; the 10 fresh independent measurements are validation-only. New raw repeat durations (nanoseconds for 32 generated tokens):

```json
{"384":[1309429938,1672212163,1495802004,1430705603,1364938097],"768":[1697460168,1527241513,1741758253,2267997937,2644344886]}
```

## Results from actual upgraded CLI

Absolute latency error = 100 × |prediction − observed median| / observed median.

| Held-out prefilled depth / context proxy | Actual median ms/step | Raw ideal ms | Raw ideal error | Raw serialized ms | Raw serialized error | Profile ms | Profile error |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 384 / 400 | 44.70955 | 26.73252 | 40.21% | 42.47853 | **4.99%** | 39.28270 | 12.14% |
| 768 / 784 | 54.42995 | 26.98976 | 50.41% | 42.79449 | **21.38%** | 42.48266 | 21.95% |
| Mean absolute percentage latency error | | | 45.31% | | **13.18%** | | 17.04% |

The explicit measured profile reduced mean error versus the raw optimistic timing by 28.27 percentage points, but **did not beat the serialized estimate** on either new holdout. Fresh depth 768 repeat latencies span 47.73–82.64 ms per generated token, emphasizing that the same nominal host/runtime does not provide a stable performance guarantee. Measured profile interpolation cannot compensate automatically for changed load. No 10/10 or generalized accuracy claim, no automatic choice of an estimator.

The new CLI makes this limitation explicit rather than silently outputting an inflated confident rate. An illustrative caller-set 15% maximum held-out error policy (not part of the frozen benchmark accuracy criterion) refuses both interpolated requests because the observed maximum is 21.95%. Requests beyond the anchor range also return null. Exact anchor values remain labeled as measurements, not new runtime observations.

## Reproduction

Follow the public binary/model download instructions and checksums in [the previous CPU report](llama-cpu-heldout-calibration.md). In a new directory, run:

```sh
llama-bench -m model.gguf -ngl 0 -t 1 -p 0 -n 32 -d 384,768 -r 5 -o json > new.json
```

Convert the samples as specified above if rebuilding the profile from newly measured data; do not count them as the same original measurements. To reproduce the **recorded sample** evaluation exactly from the repo root:

```sh
python computebudget.py validation/qwen-cpu-scenario.json \
  --profile validation/qwen-cpu-profile.json \
  --profile-identity validation/qwen-cpu-identity.json \
  --contexts 144 400 528 784 1040 1400
python computebudget.py validation/qwen-cpu-scenario.json \
  --profile validation/qwen-cpu-profile.json \
  --profile-identity validation/qwen-cpu-identity.json \
  --contexts 400 784 1400 --max-profile-error-pct 15
python -m unittest discover -v
```

The unit suite includes one recorded-sample comparison regression. Neither the tests nor hosted CI reproduce this external CPU experiment; remeasurement costs no model API but wall-clock/host resources. The raw capacity and throughput equations remain planning estimates, not real device allocation or observed throughput measurements. A new hardware/runtime/model or set of execution settings requires a new independently validated profile.
