import copy
import json
import math
import subprocess
import sys
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from calibration import LatencyProfile, strict_json
from computebudget import Scenario, estimate

ROOT = Path(__file__).parent
S = Scenario(**json.loads((ROOT / 'example.json').read_text()))
IDENTITY = dict(model_sha256='a'*64, runtime_id='runtime-build-0', hardware_id='hardware-1',
                threads=8, gpu_layers=10, generation_tokens=32, context_convention='midpoint of decode span')


def profile_doc(s=S):
    ref = asdict(s)
    del ref['context_tokens']
    return dict(schema_version=1, profile_id='test-synthetic-profile', identity=dict(IDENTITY),
                reference_scenario=ref,
                anchors=[dict(context_tokens=2048, samples_step_ms=[40, 50, 60], source='synthetic-anchor-1'),
                         dict(context_tokens=8192, samples_step_ms=[80, 90, 100], source='synthetic-anchor-2')],
                validation_points=[dict(context_tokens=5120, samples_step_ms=[65, 72, 75], source='synthetic-holdout')])


class TestCalibration(unittest.TestCase):
    def setUp(self):
        self.p = LatencyProfile.parse(profile_doc(), Scenario)

    def pred(self, context, identity=IDENTITY):
        s = replace(S, context_tokens=context)
        return self.p.predict(s, identity, estimate(s))

    def test_anchor_exact_median(self):
        r = self.pred(2048)
        self.assertEqual(r['status'], 'measured_anchor')
        self.assertEqual(r['median_step_ms'], 50)
        self.assertEqual(r['tokens_per_s'], S.batch*20)
        self.assertEqual(r['anchor_repeat_counts'], [3])

    def test_exact_upper_anchor(self):
        self.assertEqual(self.pred(8192)['median_step_ms'], 90)

    def test_interpolation_median(self):
        r = self.pred(5120)
        self.assertEqual(r['status'], 'interpolated')
        self.assertAlmostEqual(r['median_step_ms'], 70)
        self.assertEqual(r['anchor_context_tokens'], [2048, 8192])

    def test_interpolation_minmax_descriptive(self):
        r = self.pred(5120)
        self.assertEqual((r['anchor_repeat_min_step_ms'],r['anchor_repeat_max_step_ms']), (60,80))
        self.assertIn('not a prediction/confidence interval',r['variation_scope'])

    def test_no_extrapolation_below(self):
        r = self.pred(2047)
        self.assertEqual(r['status'],'outside_profile_range')
        self.assertIsNone(r['tokens_per_s'])

    def test_no_extrapolation_above(self):
        self.assertIsNone(self.pred(8193)['median_step_ms'])

    def test_identity_exact(self):
        for key, value in [('model_sha256','b'*64),('runtime_id','other'),('hardware_id','other'),
                           ('threads',9),('gpu_layers',11),('generation_tokens',16),('context_convention','start')]:
            with self.subTest(key=key), self.assertRaises(ValueError): self.pred(5120,{**IDENTITY,key:value})

    def test_identity_unknown_field(self):
        with self.assertRaises(ValueError): self.pred(5120,{**IDENTITY,'unused':1})

    def test_identity_validation(self):
        for key,value in [('model_sha256','xyz'),('threads',True),('threads',0),('gpu_layers',-1),('generation_tokens',0),('runtime_id','')]:
            with self.subTest(key=key), self.assertRaises(ValueError): self.pred(5120,{**IDENTITY,key:value})

    def test_scenario_exact_except_context(self):
        for key,value in [('batch',4),('weight_bits',8),('kv_bits',8),('device_tflops',300),('efficiency',.8),('extra_workspace_gib_per_device',2),('kv_sharded',False)]:
            s=replace(S,**{key:value})
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,'profile scenario mismatch'): self.p.predict(s,IDENTITY,estimate(s))

    def test_holdout_not_used_for_fit(self):
        d=profile_doc(); d['validation_points'][0]['samples_step_ms']=[700,720,750]
        p=LatencyProfile.parse(d,Scenario); s=replace(S,context_tokens=5120)
        r=p.predict(s,IDENTITY,estimate(s)); self.assertEqual(r['median_step_ms'],70)
        self.assertGreater(r['validation']['max_absolute_latency_error_pct'],90)

    def test_validation_error_math(self):
        v=self.p.validation_summary(); self.assertEqual(v['point_count'],1)
        self.assertAlmostEqual(v['max_absolute_latency_error_pct'], 100*2/72)
        self.assertEqual(v['points'][0]['observed_repeat_min_step_ms'],65)

    def test_validation_reports_both_unmodified_baselines(self):
        v=self.p.validation_summary(lambda ctx: estimate(replace(S,context_tokens=ctx)))
        r=v['points'][0]; raw=estimate(replace(S,context_tokens=5120))
        self.assertEqual(r['raw_optimistic_step_ms'],raw['optimistic_step_ms'])
        self.assertEqual(r['raw_serial_step_ms'],raw['serial_step_ms'])
        self.assertAlmostEqual(r['raw_serial_absolute_latency_error_pct'],100*abs(raw['serial_step_ms']-72)/72)
        self.assertIn('optimistic',v['raw_mean_absolute_latency_error_pct'])

    def test_anchor_order_and_duplicates_rejected(self):
        for xs in [[8192,2048],[2048,2048]]:
            d=profile_doc(); d['anchors'][0]['context_tokens'],d['anchors'][1]['context_tokens']=xs
            with self.assertRaises(ValueError): LatencyProfile.parse(d,Scenario)

    def test_point_repeat_validation(self):
        for bad in [[1,2], [1,2,0],[1,2,math.inf],[1,2,math.nan],[1,2,True],[1,2,10**400],[1,2,'3']]:
            d=profile_doc(); d['anchors'][0]['samples_step_ms']=bad
            with self.subTest(bad=bad),self.assertRaises(ValueError): LatencyProfile.parse(d,Scenario)

    def test_holdout_must_be_independent_context(self):
        for x in [1,2048,8192,8193]:
            d=profile_doc(); d['validation_points'][0]['context_tokens']=x
            with self.subTest(x=x), self.assertRaises(ValueError): LatencyProfile.parse(d,Scenario)

    def test_missing_holdout_rejected(self):
        d=profile_doc(); d['validation_points']=[]
        with self.assertRaises(ValueError): LatencyProfile.parse(d,Scenario)

    def test_extra_schema_field_rejected(self):
        d=profile_doc(); d['not_expected']=True
        with self.assertRaises(ValueError): LatencyProfile.parse(d,Scenario)

    def test_profile_version(self):
        for version in [False,True,0,2,'1']:
            d=profile_doc(); d['schema_version']=version
            with self.assertRaises(ValueError): LatencyProfile.parse(d,Scenario)

    def test_invalid_reference_scenario(self):
        d=profile_doc(); d['reference_scenario'].pop('batch')
        with self.assertRaises(ValueError): LatencyProfile.parse(d,Scenario)

    def test_capacity_insufficient_suppresses_calibrated_throughput(self):
        s=replace(S,memory_gib_per_device=3,context_tokens=5120)
        p=LatencyProfile.parse(profile_doc(s),Scenario)
        r=p.predict(s,IDENTITY,estimate(s)); self.assertEqual(r['status'],'estimated_capacity_insufficient')
        self.assertIsNone(r['tokens_per_s'])

    def test_strict_json_duplicate(self):
        with TemporaryDirectory() as directory:
            p=Path(directory)/'input.json'; p.write_text('{"x":1,"x":2}')
            with self.assertRaisesRegex(ValueError,'duplicate'): strict_json(p)

    def test_strict_json_nonfinite(self):
        with TemporaryDirectory() as directory:
            p=Path(directory)/'input.json'; p.write_text('{"x":NaN}')
            with self.assertRaises(ValueError): strict_json(p)

    def test_gate_refuses_interpolation(self):
        s=replace(S,context_tokens=5120)
        r=self.p.predict(s,IDENTITY,estimate(s),1.0)
        self.assertEqual(r['status'],'heldout_error_exceeds_limit'); self.assertIsNone(r['tokens_per_s'])

    def test_gate_allows_when_limit_met(self):
        s=replace(S,context_tokens=5120)
        r=self.p.predict(s,IDENTITY,estimate(s),3.0)
        self.assertEqual(r['status'],'interpolated'); self.assertEqual(r['median_step_ms'],70)

    def test_gate_does_not_discard_measured_anchor(self):
        s=replace(S,context_tokens=2048)
        r=self.p.predict(s,IDENTITY,estimate(s),0.0)
        self.assertEqual(r['status'],'measured_anchor')

    def test_gate_rejects_invalid_limits(self):
        s=replace(S,context_tokens=5120)
        for bad in [-1,float('nan'),float('inf'),True,10001,'1']:
            with self.subTest(bad=bad), self.assertRaises(ValueError): self.p.predict(s,IDENTITY,estimate(s),bad)

    def selection_case(self, holdout_values=(80,80)):
        d=profile_doc()
        d['anchors'].insert(1, dict(context_tokens=5120,samples_step_ms=[79,80,81],source='fit'))
        d['validation_points']=[dict(context_tokens=x,samples_step_ms=[y-1,y,y+1],source='heldout')
                                for x,y in zip((4096,6144),holdout_values)]
        s=replace(S,context_tokens=4096)
        baseline=lambda ctx: {'optimistic_step_ms':50,'serial_step_ms':80,'fits':True}
        return LatencyProfile.parse(d,Scenario),s,baseline

    def test_selection_uses_fit_only_and_gate_does_not_switch(self):
        p,s,b=self.selection_case()
        q,_,_=self.selection_case((50,50))
        self.assertEqual(p.select_method(b)['method'],'serial')
        self.assertEqual(q.select_method(b)['method'],'serial')
        self.assertTrue(p.select_method(b)['passes_comparison'])
        self.assertFalse(q.select_method(b)['passes_comparison'])
        r=q.predict(s,IDENTITY,b(s.context_tokens),10,b,True)
        self.assertEqual(r['status'],'selected_method_fails_holdout_comparison')
        self.assertIsNone(r['tokens_per_s'])

    def test_selection_returns_raw_with_evidence(self):
        p,s,b=self.selection_case()
        r=p.predict(s,IDENTITY,b(s.context_tokens),10,b,True)
        self.assertEqual(r['status'],'selected_raw_serial')
        self.assertEqual(r['median_step_ms'],80)
        self.assertEqual(r['tokens_per_s'],s.batch*1000/80)
        self.assertNotIn('anchor_repeat_min_step_ms',r)

    def test_selection_gate_applies_to_selected_method(self):
        p,s,b=self.selection_case((75,75))
        r=p.predict(s,IDENTITY,b(s.context_tokens),5,b,True)
        self.assertEqual(r['status'],'heldout_error_exceeds_limit')
        self.assertIsNone(r['median_step_ms'])

    def test_selection_refuses_lack_of_evidence(self):
        s=replace(S,context_tokens=5120)
        r=self.p.predict(s,IDENTITY,estimate(s),10,lambda ctx:estimate(replace(s,context_tokens=ctx)),True)
        self.assertEqual(r['status'],'insufficient_comparative_evidence')
        self.assertIsNone(r['tokens_per_s'])

    def test_selection_preserves_measured_anchor(self):
        s=replace(S,context_tokens=2048)
        r=self.p.predict(s,IDENTITY,estimate(s),0,None,True)
        self.assertEqual(r['status'],'measured_anchor')

    def test_real_interleaved_recorded_selection(self):
        root=ROOT/'validation'
        p=LatencyProfile.parse(strict_json(root/'qwen-cpu-interleaved-profile.json'),Scenario)
        s=Scenario(**strict_json(root/'qwen-cpu-scenario.json'))
        baseline=lambda ctx:estimate(replace(s,context_tokens=ctx))
        selection=p.select_method(baseline)
        self.assertEqual(selection['method'],'interpolation')
        self.assertTrue(selection['passes_comparison'])
        self.assertAlmostEqual(selection['heldout_mean_absolute_latency_error_pct']['interpolation'],5.5520539656351175)
        s=replace(s,context_tokens=176)
        self.assertEqual(p.predict(s,p.identity,estimate(s),7,baseline,True)['status'],'interpolated')
        self.assertEqual(p.predict(s,p.identity,estimate(s),5,baseline,True)['status'],'heldout_error_exceeds_limit')

    def test_selection_cli_requires_profile(self):
        r=subprocess.run([sys.executable,str(ROOT/'computebudget.py'),str(ROOT/'example.json'),'--select-profile-method'],capture_output=True,text=True)
        self.assertEqual(r.returncode,2)

    def test_cli_gate_requires_profile(self):
        r=subprocess.run([sys.executable,str(ROOT/'computebudget.py'),str(ROOT/'example.json'),'--max-profile-error-pct','10'],capture_output=True,text=True)
        self.assertEqual(r.returncode,2); self.assertIn('requires --profile',r.stderr)

    def test_cli_calibrated_sweep(self):
        with TemporaryDirectory() as directory:
            d=Path(directory); profile=d/'p.json'; identity=d/'i.json'
            profile.write_text(json.dumps(profile_doc())); identity.write_text(json.dumps(IDENTITY))
            args=[sys.executable,str(ROOT/'computebudget.py'),str(ROOT/'example.json'),'--profile',str(profile),'--profile-identity',str(identity),'--contexts','2048','5120','8193']
            rows=json.loads(subprocess.check_output(args))
            self.assertEqual([r['calibration']['status'] for r in rows],['measured_anchor','interpolated','outside_profile_range'])
            self.assertEqual(rows[1]['optimistic_step_ms'],estimate(replace(S,context_tokens=5120))['optimistic_step_ms'])
            self.assertIn('raw_mean_absolute_latency_error_pct',rows[1]['calibration']['validation'])

    def test_cli_rejects_missing_identity(self):
        r=subprocess.run([sys.executable,str(ROOT/'computebudget.py'),str(ROOT/'example.json'),'--profile','unused.json'],capture_output=True,text=True)
        self.assertEqual(r.returncode,2); self.assertIn('must be supplied together',r.stderr)

    def test_cli_old_output_exact(self):
        r=json.loads(subprocess.check_output([sys.executable,str(ROOT/'computebudget.py'),str(ROOT/'example.json')]))
        self.assertEqual(r,estimate(S)); self.assertNotIn('calibration',r)

    def test_real_recorded_profile_regression(self):
        root=ROOT/'validation'
        doc=strict_json(root/'qwen-cpu-profile.json'); identity=strict_json(root/'qwen-cpu-identity.json')
        profile=LatencyProfile.parse(doc,Scenario); scenario=Scenario(**strict_json(root/'qwen-cpu-scenario.json'))
        v=profile.validation_summary(lambda ctx: estimate(replace(scenario,context_tokens=ctx)))
        self.assertEqual([p['context_tokens'] for p in v['points']],[400,784])
        self.assertAlmostEqual(v['mean_absolute_latency_error_pct'],17.04392965825202)
        self.assertAlmostEqual(v['raw_mean_absolute_latency_error_pct']['optimistic'],45.31112515049398)
        self.assertAlmostEqual(v['raw_mean_absolute_latency_error_pct']['serial'],13.183489125678525)
        h=replace(scenario,context_tokens=784)
        self.assertEqual(profile.predict(h,identity,estimate(h),15)['status'],'heldout_error_exceeds_limit')

    def test_cli_rejects_identity_mismatch(self):
        with TemporaryDirectory() as directory:
            d=Path(directory); profile=d/'p.json'; identity=d/'i.json'
            profile.write_text(json.dumps(profile_doc())); identity.write_text(json.dumps({**IDENTITY,'hardware_id':'different'}))
            r=subprocess.run([sys.executable,str(ROOT/'computebudget.py'),str(ROOT/'example.json'),'--profile',str(profile),'--profile-identity',str(identity)],capture_output=True,text=True)
            self.assertEqual(r.returncode,2); self.assertIn('identity does not exactly match',r.stderr)


if __name__=='__main__': unittest.main()
