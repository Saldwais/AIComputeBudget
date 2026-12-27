# Same-session comparative latency profile

Predeclared: one CPU thread, zero GPU, 32 generated tokens, same model/runtime; anchors depths 64,320,640; holdouts 160,480. Each of three rounds interleaves five contexts in fixed ordering; one warmup then one recorded repeat per invocation. Select model exclusively from middle anchor (320) prediction made by linear interpolation of outer anchors vs raw serial/ideal latency, minimizing absolute percent error; report fresh holdouts independently; if chosen model is worse in mean than either baseline or exceeds configured cap, refuse prediction.

Measured 15 real CPU benchmark repetitions from the same local pinned model/runtime described in the earlier report; each sample is whole-gen wall time / 32 tokens. Shared CPU load varied, and each context has only three repeats; no confidence interval or portable throughput claim.

## Fit-only selection and independent confirmation

```json
{
  "method": "interpolation",
  "fit_mean_absolute_latency_error_pct": {
    "serial": 13.821774730920824,
    "optimistic": 45.786224314894646,
    "interpolation": 2.556359022124875
  },
  "fit_point_count": 1,
  "heldout_mean_absolute_latency_error_pct": {
    "optimistic": 49.41555140455578,
    "serial": 19.586943431582988,
    "interpolation": 5.5520539656351175
  },
  "heldout_max_absolute_latency_error_pct": {
    "serial": 23.730602923247,
    "optimistic": 51.97609847786371,
    "interpolation": 6.69501945481783
  },
  "passes_comparison": true,
  "scope": "leave-one-interior-anchor-out selection; independent holdouts only gate, never choose a winner"
}
```

## Held-out points

```json
{
  "point_count": 2,
  "mean_absolute_latency_error_pct": 5.5520539656351175,
  "max_absolute_latency_error_pct": 6.69501945481783,
  "points": [
    {
      "context_tokens": 176,
      "observed_median_step_ms": 50.01875821875,
      "predicted_step_ms": 47.813386914062505,
      "absolute_latency_error_pct": 4.409088476452404,
      "observed_repeat_min_step_ms": 42.8310739375,
      "observed_repeat_max_step_ms": 71.04372121875,
      "repeat_count": 3,
      "source": "llama-bench interleaved three rounds; depth 160; 2026-12-27T04:16:00Z, 2026-12-27T04:16:36Z, 2026-12-27T04:16:53Z",
      "raw_optimistic_step_ms": 26.582466888918297,
      "raw_serial_step_ms": 42.29421936380688,
      "raw_optimistic_absolute_latency_error_pct": 46.85500433124785,
      "raw_serial_absolute_latency_error_pct": 15.443283939918972,
      "raw_estimated_fits": true
    },
    {
      "context_tokens": 496,
      "observed_median_step_ms": 55.79894353125,
      "predicted_step_ms": 52.06319340625,
      "absolute_latency_error_pct": 6.69501945481783,
      "observed_repeat_min_step_ms": 43.20260871875,
      "observed_repeat_max_step_ms": 59.90340878125,
      "repeat_count": 3,
      "source": "llama-bench interleaved three rounds; depth 480; 2026-12-27T04:15:45Z, 2026-12-27T04:16:15Z, 2026-12-27T04:17:16Z",
      "raw_optimistic_step_ms": 26.79682969183994,
      "raw_serial_step_ms": 42.557517806482245,
      "raw_optimistic_absolute_latency_error_pct": 51.97609847786371,
      "raw_serial_absolute_latency_error_pct": 23.730602923247,
      "raw_estimated_fits": true
    }
  ],
  "scope": "caller-supplied held-out points; not a confidence interval or generalization guarantee",
  "raw_mean_absolute_latency_error_pct": {
    "optimistic": 49.41555140455578,
    "serial": 19.586943431582988
  }
}
```

Reproduce by running `python computebudget.py validation/qwen-cpu-scenario.json --profile validation/qwen-cpu-interleaved-profile.json --profile-identity validation/qwen-cpu-interleaved-identity.json --select-profile-method --contexts 176 496`. Profile lists exact source timestamps and repeat samples. The selected raw or interpolated method must beat or equal both raw baselines on held-out mean error or the guarded output refuses; this comparison is not an invitation to change the estimator based on holdouts.
