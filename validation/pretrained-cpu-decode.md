# Measured CPU decode and pretrained-model memory validation

Executed 2026-12-27 UTC against [AIComputeBudget source 9be84ded](https://github.com/Saldwais/AIComputeBudget/commit/9be84ded3997d3d2efa0b4bd86fb2dcd0b14865b). The exact tested CLI source was matched byte-for-byte to the pinned GitHub raw file.

Public pretrained model: [roneneldan/TinyStories-1M safetensors conversion revision](https://huggingface.co/roneneldan/TinyStories-1M/tree/9fc945ccdc50af7d47c2d024be9e7e876ee6631d); config says GPTNeo, 8 layers, 16 heads, hidden size 64, FP32. The checkpoint has **3,745,984 physically stored trainable F32 values**, including the tied word embeddings (15 MB), despite its model name. Its full safetensors file also stores 33,554,464 bytes of nontrainable attention-mask buffers; they are not parameters. Downloaded the first 14,996,480 bytes (header and F32 payload, HTTP range, no pickle). SHA256 of that range: `fbebb60efe5fa36a5a8046c1b0b794639cec9cd8e77b2cbfdaa865a67a89408c`. No model weights are republished here.

We ran a minimal NumPy autoregressive decode implementation using the **actual pretrained model weights**, following the publicly documented GPT-Neo [reference implementation v4.28.0](https://github.com/huggingface/transformers/blob/v4.28.0/src/transformers/models/gpt_neo/modeling_gpt_neo.py), including unscaled attention and the tied output embedding. Inputs were fixed valid token IDs (not a generated natural-language dataset). Contexts 32, 64 and 128 are all within the 256-token local attention window, so causal slicing also satisfies local attention. Prefill excluded from the timed decode step; cache preallocated and same step repeated 30 times per context, median elapsed. All 50,257 output logits finite across the measured final steps. This is a custom educational implementation, not Transformers/Ollama/MLPerf and not validated against reference-model logits, language quality or optimized speed. Intermediate NumPy dtype promotion and Python overhead can affect times; KV and stored weights are float32.

Hardware: shared AMD EPYC 9V74 cloud CPU; single BLAS thread (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`); Python 3.12.16, NumPy 2.3.5. Independently timed 512-square float32 matrix multiplication (median of 8, **0.088264 TFLOP/s**) and sum of 64 MiB float32 array (**20.408184 GB/s** effective input-byte rate). Used these as approximate CLI compute/memory inputs, not hardware vendor specification, bus limit or sustained datacenter rate. One device, 1 GiB hypothetical capacity, zero reserved/workspace (for model/KV tensor comparison only), efficiency 1, no collectives/network.

## Results from actual runs

Weight memory: measured sum of actual weight arrays = **14,983,936 bytes**, calculator = **14,983,936 bytes**. Nontrainable buffers, Python process memory, temporary allocations, KV allocator overhead and safetensors header are excluded.

| Context tokens | Allocated KV bytes | CLI KV bytes | Measured decode ms | Measured tokens/s | Optimistic CLI tokens/s | Serialized CLI tokens/s |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 131,072 | 131,072 | 4.7867 | 208.91 | 1350.19 | 1210.28 |
| 64 | 262,144 | 262,144 | 5.1541 | 194.02 | 1338.59 | 1199.87 |
| 128 | 524,288 | 524,288 | 6.3476 | 157.54 | 1315.96 | 1179.59 |

**Tensor-size arithmetic matches in all three measured cases. Throughput estimate DOES NOT match:** model optimistic rates were **6.46–8.35×** actual rates; serialized estimates were **5.79–7.49×** actual. Both observed and estimated throughput decreased with context, but the simplistic calculator omitted significant runtime/Python overhead, memory access patterns and small tensor kernels. Dominance label was memory bandwidth in the calculator, **not independently profiled hardware bottleneck**. Results clearly invalidate estimating actual Python decode performance using the current formulas and microbenchmarks alone; no adjustment/calibration was fitted afterward. Do not use these figures as evidence of generalized performance prediction or GPU/network behavior.

## Reproduce

Use a checkout of the pinned calculator source, Python, and NumPy. Run the original code below in the repo root on POSIX. Shared CPU measurements vary by machine. Safetensors file is downloaded by ranged GET; no keys, external inference APIs, paid GPUs, or user data. Only the actual numeric weights are evaluated; no file-loader execution.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python validate_pretrained_decode.py
```

Save the following as `validate_pretrained_decode.py`:
```python
import urllib.request,struct,json,hashlib,math,statistics,time,subprocess,platform,sys
import numpy as np
from pathlib import Path
rev='9fc945ccdc50af7d47c2d024be9e7e876ee6631d'
base=f'https://huggingface.co/roneneldan/TinyStories-1M/resolve/{rev}/'
def get(u,headers={}):
 return urllib.request.urlopen(urllib.request.Request(u,headers=headers),timeout=70).read()
b=get(base+'model.safetensors',{'Range':'bytes=0-14996479'})
assert len(b)==14996480
assert hashlib.sha256(b).hexdigest()=='fbebb60efe5fa36a5a8046c1b0b794639cec9cd8e77b2cbfdaa865a67a89408c'
n=struct.unpack('<Q',b[:8])[0]; meta=json.loads(b[8:8+n]); cfg=json.loads(get(base+'config.json'))
weights={}
for k,v in meta.items():
 if v.get('dtype')=='F32' and not k.endswith('masked_bias'):
  s,e=v['data_offsets']; arr=np.frombuffer(b,dtype='<f4',count=(e-s)//4,offset=8+n+s).reshape(v['shape'])
  weights[k]=arr
assert set(x.dtype for x in weights.values())=={np.dtype('float32')}
total=sum(x.size for x in weights.values()); weight_bytes=sum(x.nbytes for x in weights.values())
heads=cfg['num_heads']; layers=cfg['num_layers']; hidden=cfg['hidden_size']; dim=hidden//heads
assert cfg['activation_function']=='gelu_new';assert weight_bytes==14983936
def ln(v,w,b):
 return (v-v.mean())/np.sqrt(v.var()+cfg['layer_norm_epsilon'])*w+b
def makecache(length):
 return [(np.empty((heads,length,dim),dtype=np.float32),np.empty((heads,length,dim),dtype=np.float32)) for i in range(layers)]
def decode(token,pos,cache):
 x=weights['transformer.wte.weight'][token]+weights['transformer.wpe.weight'][pos]
 for i,(k,v) in enumerate(cache):
  p=f'transformer.h.{i}.';a=p+'attn.attention.'
  y=ln(x,weights[p+'ln_1.weight'],weights[p+'ln_1.bias'])
  q=(weights[a+'q_proj.weight']@y).reshape(heads,dim)
  k[:,pos,:]=(weights[a+'k_proj.weight']@y).reshape(heads,dim)
  v[:,pos,:]=(weights[a+'v_proj.weight']@y).reshape(heads,dim)
  # All tested contexts are within the 256-token local window; causal mask
  # is enforced by slicing to pos + 1. GPT-Neo reference uses unscaled dot product.
  logits=np.einsum('hd,hld->hl',q,k[:,:pos+1,:])
  logits-=logits.max(axis=1,keepdims=True); probs=np.exp(logits);probs/=probs.sum(axis=1,keepdims=True)
  attn=np.einsum('hl,hld->hd',probs,v[:,:pos+1,:]).reshape(hidden)
  x=x+weights[a+'out_proj.weight']@attn+weights[a+'out_proj.bias']
  y=ln(x,weights[p+'ln_2.weight'],weights[p+'ln_2.bias'])
  z=weights[p+'mlp.c_fc.weight']@y+weights[p+'mlp.c_fc.bias']
  z=.5*z*(1+np.tanh(np.sqrt(2/np.pi)*(z+.044715*z**3)))
  x=x+weights[p+'mlp.c_proj.weight']@z+weights[p+'mlp.c_proj.bias']
 x=ln(x,weights['transformer.ln_f.weight'],weights['transformer.ln_f.bias'])
 return weights['transformer.wte.weight']@x
def bench(fn,count):
 fn()
 samples=[]
 for _ in range(count):
  start=time.perf_counter();out=fn();samples.append(time.perf_counter()-start)
 return statistics.median(samples),out
# independent 1-thread empirical compute and memory microbenchmarks
a=np.ones((512,512),np.float32); m=np.ones(16*1024*1024,np.float32)
dt,_=bench(lambda:a@a,8); flops=(2*512**3/dt)/1e12
dt,v=bench(lambda:np.sum(m,dtype=np.float32),8); bandwidth=m.nbytes/dt/1e9
tool=Path('computebudget.py')
assert tool.read_bytes()==get('https://raw.githubusercontent.com/Saldwais/AIComputeBudget/9be84ded3997d3d2efa0b4bd86fb2dcd0b14865b/computebudget.py')
print(json.dumps(dict(model_rev=rev,numpy=np.__version__,python=platform.python_version(),parameters=total,weight_bytes=weight_bytes,layers=layers,heads=heads,head_dim=dim,micro_tflops=flops,micro_bandwidth_GBps=bandwidth,storage_buffer_bytes=48550912-8-n-weight_bytes)))
for context in [32,64,128]:
 cache=makecache(context)
 for pos in range(context-1):
  decode((123+17*pos)%cfg['vocab_size'],pos,cache)
 dt,res=bench(lambda:decode((123+17*(context-1))%cfg['vocab_size'],context-1,cache),30)
 assert res.shape==(cfg['vocab_size'],) and np.all(np.isfinite(res))
 kb=sum(k.nbytes+v.nbytes for k,v in cache)
 s=dict(parameters=total,layers=layers,kv_heads=heads,head_dim=dim,weight_bits=32,kv_bits=32,batch=1,context_tokens=context,devices=1,memory_gib_per_device=1,reserved_gib_per_device=0,extra_workspace_gib_per_device=0,device_tflops=flops,device_bandwidth_gb_s=bandwidth,efficiency=1,collective_bytes_per_step=0,network_gb_s=1,collective_latency_us=0,collectives_per_step=0,kv_sharded=True)
 proc=subprocess.run([sys.executable,str(tool),'/dev/stdin'],input=json.dumps(s),capture_output=True,text=True,check=True)
 r=json.loads(proc.stdout); assert math.isclose(r['weight_gib_total']*2**30,weight_bytes); assert math.isclose(r['kv_gib_total']*2**30,kb)
 print(json.dumps(dict(context=context,actual_kv_cache_bytes=kb,estimated_kv_cache_bytes=r['kv_gib_total']*2**30,observed_ms=dt*1000,observed_tokens_s=1/dt,optimistic_tokens_s=r['optimistic_tokens_per_s'],serialized_tokens_s=r['serial_tokens_per_s'],bottlenecks=r['bottlenecks'],output_argmax=int(np.argmax(res)),output_finite=int(np.isfinite(res).sum()),mem_ok=r['fits'])))
```
