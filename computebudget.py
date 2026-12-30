"""Deterministic memory-, compute- and network-budget estimator for inference."""
from __future__ import annotations
import argparse
from dataclasses import dataclass, asdict
import json
import math
from pathlib import Path
from calibration import LatencyProfile, strict_json


def num(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high or not math.isfinite(value):
        raise ValueError(f"{name} must be finite and in [{low}, {high}]")
    return float(value)


def integer(value, name, low=1, high=10**10):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return value


@dataclass(frozen=True)
class Scenario:
    parameters: int
    layers: int
    kv_heads: int
    head_dim: int
    weight_bits: float
    kv_bits: float
    batch: int
    context_tokens: int
    devices: int
    memory_gib_per_device: float
    reserved_gib_per_device: float
    extra_workspace_gib_per_device: float
    device_tflops: float
    device_bandwidth_gb_s: float
    efficiency: float
    collective_bytes_per_step: int
    network_gb_s: float
    collective_latency_us: float
    collectives_per_step: int
    kv_sharded: bool

    def __post_init__(self):
        for n in ("parameters", "layers", "kv_heads", "head_dim", "batch", "context_tokens", "devices"):
            integer(getattr(self,n), n, 1, 10**12)
        integer(self.collective_bytes_per_step,"collective_bytes_per_step",0,10**15)
        integer(self.collectives_per_step,"collectives_per_step",0,10**6)
        for name in ("weight_bits","kv_bits"):
            num(getattr(self,name),name,1,64)
        for name in ("memory_gib_per_device","device_tflops","device_bandwidth_gb_s","network_gb_s"):
            num(getattr(self,name),name,0.001,10**9)
        for name in ("reserved_gib_per_device","extra_workspace_gib_per_device","collective_latency_us"):
            num(getattr(self,name),name,0,10**9)
        num(self.efficiency,"efficiency",0.001,1)
        if type(self.kv_sharded) is not bool:
            raise ValueError("kv_sharded must be boolean")
        if self.reserved_gib_per_device >= self.memory_gib_per_device:
            raise ValueError("Reserved memory must be less than device memory")
        if self.devices == 1 and (self.collective_bytes_per_step or self.collectives_per_step):
            raise ValueError("Collectives require multiple devices")
        if not self.collectives_per_step and self.collective_bytes_per_step:
            raise ValueError("Nonzero collective bytes require collectives_per_step > 0")


def estimate(s: Scenario) -> dict:
    """Estimate one autoregressive decode step for a dense decoder.

    Weight memory is evenly sharded; KV may be replicated or evenly sharded.
    Decimal GB/s for bandwidth, binary GiB for capacity.
    """
    gib=2**30
    weights = s.parameters*s.weight_bits/8
    kv = 2*s.layers*s.kv_heads*s.head_dim*s.batch*s.context_tokens*s.kv_bits/8
    weight_per = weights/s.devices
    kv_per = kv/(s.devices if s.kv_sharded else 1)
    required = (weight_per+kv_per)/gib+s.extra_workspace_gib_per_device
    usable = s.memory_gib_per_device-s.reserved_gib_per_device
    # Dense weight matmul operations (~2 FLOP/parameter/token) plus a
    # simplified QK and AV attention term. Query heads are not provided;
    # use KV heads as lower-bound assuming equal query/KV heads.
    flops = 2*s.parameters*s.batch + 4*s.layers*s.kv_heads*s.head_dim*s.batch*s.context_tokens
    compute_s = flops/(s.device_tflops*1e12*s.devices*s.efficiency)
    memory_s = (weight_per + kv_per)/(s.device_bandwidth_gb_s*1e9*s.efficiency)
    network_s = s.collective_bytes_per_step/(s.network_gb_s*1e9) + s.collectives_per_step*s.collective_latency_us/1e6
    phases={"compute":compute_s,"memory_bandwidth":memory_s,"network":network_s}
    modeled=max(phases.values())
    bottlenecks=[key for key,value in phases.items() if math.isclose(value,modeled,rel_tol=1e-9)]
    fits=required<=usable
    if not fits:
        bottlenecks.insert(0,"memory_capacity")
    return {"weight_gib_total":weights/gib,"kv_gib_total":kv/gib,
            "required_gib_per_device":required,"usable_gib_per_device":usable,
            "headroom_gib_per_device":usable-required,"fits":fits,
            "decode_flops_per_step":flops,
            "compute_time_ms":compute_s*1000,"memory_time_ms":memory_s*1000,
            "network_time_ms":network_s*1000,"bottlenecks":bottlenecks,
            "optimistic_step_ms":modeled*1000,
            "serial_step_ms":sum(phases.values())*1000,
            "optimistic_tokens_per_s":s.batch/modeled if fits else None,
            "serial_tokens_per_s":s.batch/sum(phases.values()) if fits else None}


def sweep(s: Scenario, contexts: list[int]) -> list[dict]:
    if not contexts: raise ValueError("At least one context length is required")
    return [dict(context_tokens=t, **estimate(Scenario(**{**asdict(s),"context_tokens":t}))) for t in contexts]


def capacity(s: Scenario) -> dict:
    """Find memory-capacity limits using the same arithmetic as estimate().

    The two limits are alternatives: maximum batch at the supplied context,
    and maximum context at the supplied batch.
    """
    gib=2**30
    usable=s.memory_gib_per_device-s.reserved_gib_per_device
    weights=s.parameters*s.weight_bits/8/s.devices
    limit=10**12

    def largest(field):
        def fits(n):
            batch,context=(n,s.context_tokens) if field=="batch" else (s.batch,n)
            total_kv=2*s.layers*s.kv_heads*s.head_dim*batch*context*s.kv_bits/8
            kv_per=total_kv/(s.devices if s.kv_sharded else 1)
            required=(weights+kv_per)/gib+s.extra_workspace_gib_per_device
            return required<=usable
        lo,hi=0,limit
        while lo<hi:
            mid=(lo+hi+1)//2
            if fits(mid): lo=mid
            else: hi=mid-1
        return {"maximum":lo,"none_fit":lo==0,"validation_limit_reached":lo==limit}

    batch=largest("batch")
    context=largest("context_tokens")
    return {"maximum_batch_at_context":{"context_tokens":s.context_tokens,**batch},
            "maximum_context_at_batch":{"batch":s.batch,**context},
            "current":estimate(s),
            "limitations":"Memory capacity only. The two maximums are alternatives, not one configuration. Does not check model context limits or latency."}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", type=Path)
    parser.add_argument("--contexts", type=int, nargs="+", help="Sweep context lengths")
    parser.add_argument("--capacity", action="store_true", help="Find maximum batch and maximum context that fit in memory")
    parser.add_argument("--profile", type=Path, help="optional measured latency profile (JSON)")
    parser.add_argument("--profile-identity", type=Path, help="required caller-asserted runtime/model/hardware identity JSON when using --profile")
    parser.add_argument("--max-profile-error-pct", type=float, help="refuse interpolation if maximum held-out absolute latency error exceeds this caller-specified percent")
    parser.add_argument("--select-profile-method", action="store_true", help="select using anchors only and gate with independent holdouts")
    args=parser.parse_args(argv)
    try:
        if (args.profile is None) != (args.profile_identity is None):
            raise ValueError("--profile and --profile-identity must be supplied together")
        if args.profile is None and args.select_profile_method:
            raise ValueError("--select-profile-method requires --profile")
        if args.profile is None and args.max_profile_error_pct is not None:
            raise ValueError("--max-profile-error-pct requires --profile")
        if args.capacity and (args.contexts or args.profile is not None):
            raise ValueError("--capacity cannot be combined with --contexts or --profile")
        s=Scenario(**strict_json(args.scenario))
        if args.capacity:
            report=capacity(s)
        else:
            report=sweep(s,args.contexts) if args.contexts else estimate(s)
        if args.profile is not None:
            profile=LatencyProfile.parse(strict_json(args.profile),Scenario)
            identity=strict_json(args.profile_identity)
            def attach_calibration(raw, scenario):
                def baseline_at(context):
                    return estimate(Scenario(**{**asdict(scenario),"context_tokens":context}))
                return {**raw, "calibration": profile.predict(scenario,identity,raw,args.max_profile_error_pct,baseline_at,args.select_profile_method)}
            if args.contexts:
                report=[attach_calibration(r,Scenario(**{**asdict(s),"context_tokens":r["context_tokens"]})) for r in report]
            else:
                report=attach_calibration(report,s)
    except (ValueError, TypeError, OSError) as exc:
        parser.exit(2,f"Error: {exc}\n")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
