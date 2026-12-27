"""Explicit, measured, identity-bound decode-latency profiles (no extrapolation)."""
from __future__ import annotations
from bisect import bisect_left
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
from statistics import median


SCHEMA_VERSION = 1
IDENTITY_FIELDS = {'model_sha256', 'runtime_id', 'hardware_id', 'threads',
                   'gpu_layers', 'generation_tokens', 'context_convention'}


def strict_json(path: Path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f'duplicate JSON key: {key}')
            result[key] = value
        return result
    def reject_constant(value):
        raise ValueError(f'invalid JSON numeric constant: {value}')
    return json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique,
                      parse_constant=reject_constant)


def obj_fields(value, expected, label):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError(f'{label} requires exactly these fields: {sorted(expected)}')
    return value


def positive_int(value, label, low=1, high=10**12):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f'{label} must be an integer in [{low}, {high}]')
    return value


def nonempty_text(value, label, max_len=1024):
    if not isinstance(value, str) or not value.strip() or len(value) > max_len:
        raise ValueError(f'{label} must be a nonempty string of at most {max_len} characters')
    return value


def checked_identity(value):
    """Identity is an exact caller assertion, not a hardware attestation."""
    value = obj_fields(value, IDENTITY_FIELDS, 'profile identity')
    if not isinstance(value['model_sha256'], str) or not re.fullmatch(r'[0-9a-f]{64}', value['model_sha256']):
        raise ValueError('model_sha256 must be a lowercase SHA-256 hex digest')
    for key in ('runtime_id', 'hardware_id', 'context_convention'):
        nonempty_text(value[key], key)
    positive_int(value['threads'], 'threads', high=10**6)
    positive_int(value['gpu_layers'], 'gpu_layers', low=0, high=10**6)
    positive_int(value['generation_tokens'], 'generation_tokens', high=10**6)
    return dict(value)


@dataclass(frozen=True)
class Point:
    context_tokens: int
    samples_step_ms: tuple[float, ...]
    source: str

    @property
    def latency_ms(self):
        return median(self.samples_step_ms)


def points(value, label, min_count):
    if not isinstance(value, list) or not min_count <= len(value) <= 10_000:
        raise ValueError(f'{label} requires {min_count}..10000 points')
    result = []
    for index, item in enumerate(value):
        item = obj_fields(item, {'context_tokens', 'samples_step_ms', 'source'}, f'{label}[{index}]')
        context = positive_int(item['context_tokens'], 'context_tokens')
        samples = item['samples_step_ms']
        if not isinstance(samples, list) or not 3 <= len(samples) <= 1000:
            raise ValueError('each point requires 3..1000 measured repeat latencies in ms per decode step')
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or
               not 1e-6 <= x <= 1e9 or not math.isfinite(x) for x in samples):
            raise ValueError('samples_step_ms must contain finite positive milliseconds in [1e-6,1e9]')
        result.append(Point(context, tuple(float(x) for x in samples), nonempty_text(item['source'], 'source')))
    if any(a.context_tokens >= b.context_tokens for a, b in zip(result, result[1:])):
        raise ValueError(f'{label} context_tokens must be strictly increasing without duplicates')
    return tuple(result)


@dataclass(frozen=True)
class LatencyProfile:
    profile_id: str
    identity: dict
    reference_scenario: dict
    anchors: tuple[Point, ...]
    validation_points: tuple[Point, ...]

    @classmethod
    def parse(cls, value, scenario_cls):
        value = obj_fields(value, {'schema_version', 'profile_id', 'identity', 'reference_scenario',
                                  'anchors', 'validation_points'}, 'profile')
        if type(value['schema_version']) is not int or value['schema_version'] != SCHEMA_VERSION:
            raise ValueError('unsupported profile schema_version')
        profile_id = nonempty_text(value['profile_id'], 'profile_id', 160)
        identity = checked_identity(value['identity'])
        anchors = points(value['anchors'], 'anchors', 2)
        validation = points(value['validation_points'], 'validation_points', 1)
        reference = value['reference_scenario']
        if not isinstance(reference, dict) or 'context_tokens' in reference:
            raise ValueError('reference_scenario must omit context_tokens and include every other Scenario field')
        try:
            reference = asdict(scenario_cls(**reference, context_tokens=anchors[0].context_tokens))
        except (TypeError, ValueError) as exc:
            raise ValueError(f'invalid reference_scenario: {exc}') from exc
        del reference['context_tokens']
        anchor_contexts = {p.context_tokens for p in anchors}
        if any(not anchors[0].context_tokens < p.context_tokens < anchors[-1].context_tokens or
               p.context_tokens in anchor_contexts for p in validation):
            raise ValueError('held-out validation contexts must be strictly inside anchor range and disjoint from anchors')
        return cls(profile_id, identity, reference, anchors, validation)

    def check_compatibility(self, scenario, identity):
        if checked_identity(identity) != self.identity:
            raise ValueError('profile identity does not exactly match asserted runtime/model/hardware settings')
        reference = asdict(scenario)
        del reference['context_tokens']
        different = sorted(k for k in reference if reference[k] != self.reference_scenario[k])
        if different:
            raise ValueError(f'profile scenario mismatch (except context_tokens): {different}')

    def _interpolate(self, context):
        if not self.anchors[0].context_tokens <= context <= self.anchors[-1].context_tokens:
            return None
        idx = bisect_left(self.anchors, context, key=lambda point: point.context_tokens)
        if self.anchors[idx].context_tokens == context:
            p = self.anchors[idx]
            return {'status': 'measured_anchor', 'median_step_ms': p.latency_ms,
                    'anchor_repeat_min_step_ms': min(p.samples_step_ms),
                    'anchor_repeat_max_step_ms': max(p.samples_step_ms),
                    'anchor_context_tokens': [p.context_tokens], 'anchor_repeat_counts': [len(p.samples_step_ms)]}
        a, b = self.anchors[idx - 1], self.anchors[idx]
        w = (context - a.context_tokens) / (b.context_tokens - a.context_tokens)
        mix = lambda x, y: (1 - w) * x + w * y
        return {'status': 'interpolated', 'median_step_ms': mix(a.latency_ms, b.latency_ms),
                'anchor_repeat_min_step_ms': mix(min(a.samples_step_ms), min(b.samples_step_ms)),
                'anchor_repeat_max_step_ms': mix(max(a.samples_step_ms), max(b.samples_step_ms)),
                'anchor_context_tokens': [a.context_tokens, b.context_tokens],
                'anchor_repeat_counts': [len(a.samples_step_ms), len(b.samples_step_ms)]}

    def validation_summary(self, baseline_at=None):
        results = []
        for p in self.validation_points:
            predicted = self._interpolate(p.context_tokens)
            observed = p.latency_ms
            est = predicted['median_step_ms']
            results.append({'context_tokens': p.context_tokens, 'observed_median_step_ms': observed,
                            'predicted_step_ms': est,
                            'absolute_latency_error_pct': 100 * abs(est - observed) / observed,
                            'observed_repeat_min_step_ms': min(p.samples_step_ms),
                            'observed_repeat_max_step_ms': max(p.samples_step_ms),
                            'repeat_count': len(p.samples_step_ms), 'source': p.source})
            if baseline_at is not None:
                baseline = baseline_at(p.context_tokens)
                ideal, serial = baseline['optimistic_step_ms'], baseline['serial_step_ms']
                results[-1].update(raw_optimistic_step_ms=ideal, raw_serial_step_ms=serial,
                                   raw_optimistic_absolute_latency_error_pct=100*abs(ideal-observed)/observed,
                                   raw_serial_absolute_latency_error_pct=100*abs(serial-observed)/observed,
                                   raw_estimated_fits=baseline['fits'])
        errors = [r['absolute_latency_error_pct'] for r in results]
        summary = {'point_count': len(results), 'mean_absolute_latency_error_pct': sum(errors)/len(errors),
                   'max_absolute_latency_error_pct': max(errors), 'points': results,
                   'scope': 'caller-supplied held-out points; not a confidence interval or generalization guarantee'}
        if baseline_at is not None:
            summary['raw_mean_absolute_latency_error_pct'] = {mode: sum(r[f'raw_{mode}_absolute_latency_error_pct'] for r in results)/len(results)
                                                              for mode in ('optimistic','serial')}
        return summary

    def select_method(self, baseline_at):
        """Select using interior anchors only; holdouts never influence the choice."""
        if baseline_at is None or len(self.anchors) < 3 or len(self.validation_points) < 2:
            return None
        errs = {k: [] for k in ('serial', 'optimistic', 'interpolation')}
        def error(pred, observed):
            return 100 * abs(pred - observed) / observed
        for a, p, b in zip(self.anchors, self.anchors[1:], self.anchors[2:]):
            raw = baseline_at(p.context_tokens)
            w = (p.context_tokens - a.context_tokens) / (b.context_tokens - a.context_tokens)
            predictions = {'serial': raw['serial_step_ms'], 'optimistic': raw['optimistic_step_ms'],
                           'interpolation': (1-w)*a.latency_ms + w*b.latency_ms}
            for method, pred in predictions.items():
                errs[method].append(error(pred, p.latency_ms))
        fit = {method: sum(e)/len(e) for method,e in errs.items()}
        chosen = min(fit, key=fit.get)
        heldout = self.validation_summary(baseline_at)
        points = heldout['points']
        means = {**heldout['raw_mean_absolute_latency_error_pct'],
                 'interpolation': heldout['mean_absolute_latency_error_pct']}
        maxima = {mode: max(r[f'raw_{mode}_absolute_latency_error_pct'] for r in points)
                  for mode in ('serial','optimistic')}
        maxima['interpolation'] = heldout['max_absolute_latency_error_pct']
        return {'method': chosen, 'fit_mean_absolute_latency_error_pct': fit,
                'fit_point_count': len(self.anchors)-2,
                'heldout_mean_absolute_latency_error_pct': means,
                'heldout_max_absolute_latency_error_pct': maxima,
                'passes_comparison': means[chosen] <= min(means['serial'], means['optimistic']),
                'scope': 'leave-one-interior-anchor-out selection; independent holdouts only gate, never choose a winner'}

    def predict(self, scenario, identity, raw, max_validation_error_pct=None, baseline_at=None, select_method=False):
        self.check_compatibility(scenario, identity)
        if max_validation_error_pct is not None and (isinstance(max_validation_error_pct, bool) or
                not isinstance(max_validation_error_pct, (int,float)) or not 0 <= max_validation_error_pct <= 10000 or
                not math.isfinite(max_validation_error_pct)):
            raise ValueError('max_validation_error_pct must be finite in [0,10000]')
        report = {'profile_id': self.profile_id, 'identity': dict(self.identity),
                  'profile_context_range_tokens': [self.anchors[0].context_tokens, self.anchors[-1].context_tokens],
                  'context_tokens': scenario.context_tokens, 'median_step_ms': None,
                  'tokens_per_s': None, 'validation': self.validation_summary(baseline_at),
                  'max_validation_error_pct': max_validation_error_pct,
                  'variation_scope': 'anchor repeat extrema (interpolated when needed), descriptive only; not a prediction/confidence interval'}
        if not raw['fits']:
            report['status'] = 'estimated_capacity_insufficient'
            return report
        estimate = self._interpolate(scenario.context_tokens)
        if estimate is None:
            report['status'] = 'outside_profile_range'
            return report
        if select_method:
            selection = self.select_method(baseline_at)
            report['method_selection'] = selection
            if estimate['status'] == 'interpolated':
                if selection is None:
                    report['status'] = 'insufficient_comparative_evidence'
                    return report
                method = selection['method']
                if not selection['passes_comparison']:
                    report['status'] = 'selected_method_fails_holdout_comparison'
                    return report
                if max_validation_error_pct is not None and selection['heldout_max_absolute_latency_error_pct'][method] > max_validation_error_pct:
                    report['status'] = 'heldout_error_exceeds_limit'
                    return report
                if method != 'interpolation':
                    report['status'] = 'selected_raw_' + method
                    report['median_step_ms'] = raw[method+'_step_ms']
                    report['tokens_per_s'] = scenario.batch * 1000 / report['median_step_ms']
                    report['variation_scope'] = 'raw estimate selected by anchor evidence; no predictive variation interval'
                    return report
        if (estimate['status'] == 'interpolated' and max_validation_error_pct is not None and
                report['validation']['max_absolute_latency_error_pct'] > max_validation_error_pct):
            report['status'] = 'heldout_error_exceeds_limit'
            return report
        report.update(estimate)
        report['tokens_per_s'] = scenario.batch * 1000 / estimate['median_step_ms']
        return report
