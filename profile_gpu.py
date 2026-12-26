"""Controlled CUDA inference microprofile, no training and no actual user workload."""
import argparse,copy,json,math,platform,statistics,subprocess,time,os
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
P=Path(__file__).resolve().parent
D=128;SHAPES=[(1,128),(4,128),(1,512),(4,512),(1,2048)]
class MLP(nn.Module):
 def __init__(self):super().__init__();self.norm=nn.LayerNorm(D);self.a=nn.Linear(D,D*4);self.b=nn.Linear(D*4,D)
 def forward(self,x):return x+self.b(F.gelu(self.a(self.norm(x))))
class Attn(nn.Module):
 def __init__(self,eager):super().__init__();self.norm=nn.LayerNorm(D);self.qkv=nn.Linear(D,3*D);self.out=nn.Linear(D,D);self.eager=eager
 def forward(self,x):
  b,s,d=x.shape;q,k,v=self.qkv(self.norm(x)).view(b,s,3,2,64).permute(2,0,3,1,4).unbind(0)
  y=F.softmax((q@k.transpose(-1,-2))*(64**-.5),dim=-1)@v if self.eager else F.scaled_dot_product_attention(q,k,v,dropout_p=0.,is_causal=False)
  return x+self.out(y.transpose(1,2).contiguous().view(b,s,d))
class CNN(nn.Module):
 def __init__(self):super().__init__();self.norm=nn.GroupNorm(8,D);self.a=nn.Conv2d(D,D,3,padding=1);self.b=nn.Conv2d(D,D,3,padding=1)
 def forward(self,x):
  b,s,d=x.shape;h=int(math.sqrt(s));h=2**int(math.log2(h));w=s//h;y=x.transpose(1,2).reshape(b,d,h,w);z=y+self.b(F.gelu(self.a(self.norm(y))));return z.flatten(2).transpose(1,2)
def guard(idle=False):
 s=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],text=True).strip().splitlines()[0];a,b,c=map(float,s.split(','));
 if a>14500 or c>82 or (idle and (a>1600 or b>5)):raise RuntimeError(f'GPU guard {a}/{b}/{c}')
 return [a,b,c]
def quantile(x,p):return sorted(x)[math.ceil(len(x)*p)-1]
def timing(model,x):
 with torch.inference_mode():
  for _ in range(10):model(x)
  torch.cuda.synchronize();base=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats();gpu=[];host=[]
  for _ in range(40):
   a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);torch.cuda.synchronize();start=time.perf_counter_ns();a.record();y=model(x);b.record();b.synchronize();host.append((time.perf_counter_ns()-start)/1e6);gpu.append(a.elapsed_time(b));del y
  peak=torch.cuda.max_memory_allocated();return {'gpu_median_ms':statistics.median(gpu),'gpu_p95_ms':quantile(gpu,.95),'host_sync_median_ms':statistics.median(host),'events_ms':gpu,'host_ms':host,'allocated_before_mib':base/2**20,'peak_allocated_mib':peak/2**20,'peak_increment_mib':(peak-base)/2**20}
def profile(model,x,trace):
 from torch.profiler import profile,ProfilerActivity
 try:
  with torch.inference_mode(),profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=True,profile_memory=True) as prof:
   for _ in range(5):model(x)
   torch.cuda.synchronize()
  keys=prof.key_averages();rows=[]
  for k in keys:
   rows.append({'op':k.key,'calls':k.count,'cpu_self_us':k.self_cpu_time_total,'device_self_us':getattr(k,'self_device_time_total',0.)})
  rows.sort(key=lambda r:-r['device_self_us']);prof.export_chrome_trace(str(trace));return {'status':'ok','top_ops':rows[:12],'device_self_us_sum':sum(r['device_self_us'] for r in rows),'note':'five profiler iterations, overhead; not baseline event timing'}
 except Exception as e:
  # profiler support varies on Windows; preserve failure, base timings still valid.
  return {'status':'unavailable','error':type(e).__name__+': '+str(e)[:250]}
def main():
 a=argparse.ArgumentParser();a.add_argument('--out',type=Path,default=P/'results.json');a.add_argument('--live',action='store_true');args=a.parse_args()
 if not args.live:print('CPU plan only',SHAPES);return
 guard(True);torch.manual_seed(12);torch.cuda.manual_seed_all(12);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.set_num_threads(4)
 # eager and SDPA have identical weights; different operator implementations, not a model-quality comparison
 cpu={'mlp':MLP().eval(),'cnn':CNN().eval(),'attention_eager':Attn(True).eval()};cpu['attention_sdpa']=copy.deepcopy(cpu['attention_eager']);cpu['attention_sdpa'].eager=False
 res={'protocol':{'GPU':torch.cuda.get_device_name(0),'torch':torch.__version__,'python':platform.python_version(),'D':D,'shapes':SHAPES,'dtypes':['float32','float16','bfloat16'],'events':'10 warmups,40 synchronized CUDA events each config / host sync separately, no transfers or model load','TF32':False,'matched_activation_shape':True,'caveats':'different operators have different FLOPs/accesses; peak allocator increment not board VRAM; profiler overhead not baseline; no factory or LLM end-to-end claim'},'rows':[],'profiles':{},'transfer':[]}
 for b,s in SHAPES:
  torch.manual_seed(2026+b*100+s);source=torch.randn(b,s,D);tests={}
  for label,m in cpu.items():
   fp=copy.deepcopy(m).cuda().eval();x=source.cuda();
   with torch.inference_mode():ref=fp(x).float().cpu()
   del fp,x;torch.cuda.empty_cache()
   for dtype in (torch.float32,torch.float16,torch.bfloat16):
    if dtype==torch.bfloat16 and not torch.cuda.is_bf16_supported():continue
    model=copy.deepcopy(m).to('cuda',dtype=dtype).eval();x=source.to('cuda',dtype=dtype)
    with torch.inference_mode():y=model(x).float().cpu();assert torch.isfinite(y).all();rel=float((y-ref).norm()/ref.norm().clamp_min(1e-12));err=float((y-ref).abs().max())
    tm=timing(model,x);row={'operator':label,'batch':b,'seq_or_pixels':s,'dtype':str(dtype),'relative_l2_error_vs_fp32':rel,'max_abs_error':err,**tm,'board_after':guard()};res['rows'].append(row);print(label,b,s,str(dtype),round(tm['gpu_median_ms'],4),round(tm['peak_increment_mib'],3),flush=True)
    if (b,s)==(4,512) and dtype==torch.float16:res['profiles'][label]=profile(model,x,args.out.parent/('trace-'+label+'.json'))
    del model,x,y;torch.cuda.empty_cache();args.out.write_text(json.dumps(res,indent=2),encoding='utf8')
 # Actual GPU copy throughput with preallocated tensors, read+write effective bandwidth proxy, no roofline peak claim.
 for n in (2**20,2**24):
  src=torch.randn(n,device='cuda',dtype=torch.float32);dst=torch.empty_like(src);torch.cuda.synchronize();ts=[]
  for _ in range(10):dst.copy_(src)
  for _ in range(40):
   a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record();dst.copy_(src);b.record();b.synchronize();ts.append(a.elapsed_time(b))
  m=statistics.median(ts);res['transfer'].append({'n':n,'bytes_read_plus_written':2*n*4,'median_ms':m,'GBps_effective':2*n*4/(m/1000)/1e9,'events_ms':ts,'note':'device-to-device copy effective read+write estimate; may involve cache; not DRAM counters'});del src,dst;torch.cuda.empty_cache()
 res['final_board']=guard();args.out.write_text(json.dumps(res,indent=2),encoding='utf8');print('COMPLETE',len(res['rows']), 'profiles', {k:v['status'] for k,v in res['profiles'].items()},flush=True)
if __name__=='__main__':main()
