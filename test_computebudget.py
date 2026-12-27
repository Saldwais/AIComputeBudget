import unittest
from pathlib import Path
import json
from dataclasses import replace
import subprocess
import sys
import math
from computebudget import Scenario, estimate, sweep

ROOT=Path(__file__).parent
S=Scenario(**json.loads((ROOT/'example.json').read_text()))

class TestCompute(unittest.TestCase):
    def test_weights(self): self.assertAlmostEqual(estimate(S)['weight_gib_total'],14e9/2**30)
    def test_kv(self): self.assertEqual(estimate(S)['kv_gib_total'],4)
    def test_memory_requirement(self): self.assertAlmostEqual(estimate(S)['required_gib_per_device'],7e9/2**30+2+1)
    def test_replication(self): self.assertAlmostEqual(estimate(replace(S,kv_sharded=False))['required_gib_per_device'],estimate(S)['required_gib_per_device']+2)
    def test_context_scale(self): self.assertEqual(estimate(replace(S,context_tokens=8192))['kv_gib_total'],8)
    def test_weight_quantization(self): self.assertAlmostEqual(estimate(replace(S,weight_bits=8))['weight_gib_total'],estimate(S)['weight_gib_total']/2)
    def test_usable(self): self.assertEqual(estimate(S)['usable_gib_per_device'],22)
    def test_fits(self): self.assertTrue(estimate(S)['fits'])
    def test_oom(self):
        e=estimate(replace(S,context_tokens=1_000_000)); self.assertFalse(e['fits']); self.assertIn('memory_capacity',e['bottlenecks']); self.assertIsNone(e['optimistic_tokens_per_s'])
    def test_bw_bottleneck(self): self.assertEqual(estimate(S)['bottlenecks'],['memory_bandwidth'])
    def test_compute_bottleneck(self): self.assertIn('compute',estimate(replace(S,device_tflops=.1))['bottlenecks'])
    def test_network_bottleneck(self): self.assertIn('network',estimate(replace(S,network_gb_s=.01))['bottlenecks'])
    def test_network_formula(self): self.assertAlmostEqual(estimate(S)['network_time_ms'],.8)
    def test_compute_formula(self):
        flops=2*7e9*8+4*32*8*128*8*4096
        self.assertAlmostEqual(estimate(S)['compute_time_ms'],flops/(100e12*2*.6)*1000)
    def test_bound(self):
        e=estimate(S); self.assertGreaterEqual(e['optimistic_tokens_per_s'],e['serial_tokens_per_s'])
    def test_single_device(self):
        e=estimate(replace(S,devices=1,collective_bytes_per_step=0,collectives_per_step=0)); self.assertEqual(e['network_time_ms'],0)
    def test_latency_only(self): self.assertAlmostEqual(estimate(replace(S,collective_bytes_per_step=0))['network_time_ms'],.64)
    def test_sweep(self):
        results=sweep(S,[2048,4096,8192]); self.assertEqual([x['kv_gib_total'] for x in results],[2,4,8])
    def test_empty_sweep(self):
        with self.assertRaises(ValueError): sweep(S,[])
    def test_invalid(self):
        for c in [dict(devices=0),dict(batch=True),dict(weight_bits=0),dict(context_tokens=0),dict(network_gb_s=0),dict(efficiency=math.nan),dict(reserved_gib_per_device=24),dict(kv_sharded='false'),dict(devices=1),dict(collectives_per_step=0),dict(extra_workspace_gib_per_device=-1)]:
            with self.subTest(change=c),self.assertRaises(ValueError): replace(S,**c)
    def test_huge_integer(self):
        with self.assertRaises(ValueError): replace(S,device_tflops=10**400)
    def test_context_monotonicity(self):
        outputs=sweep(S,[128,256,512,1024,2048,4096,8192])
        self.assertTrue(all(b['required_gib_per_device']>=a['required_gib_per_device'] for a,b in zip(outputs,outputs[1:])))
    def test_exact_capacity(self):
        s=replace(S,memory_gib_per_device=estimate(S)['required_gib_per_device']+S.reserved_gib_per_device); self.assertTrue(estimate(s)['fits'])
    def test_cli(self):
        p=subprocess.run([sys.executable,str(ROOT/'computebudget.py'),str(ROOT/'example.json'),'--contexts','2048','4096'],capture_output=True,text=True,check=True); self.assertEqual(len(json.loads(p.stdout)),2)
    def test_cli_bad(self):
        p=subprocess.run([sys.executable,str(ROOT/'computebudget.py'),'missing.json'],capture_output=True,text=True); self.assertEqual(p.returncode,2); self.assertIn('Error:',p.stderr)
if __name__=='__main__': unittest.main()
