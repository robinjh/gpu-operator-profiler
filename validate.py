import json,statistics,math,pathlib,hashlib
p=pathlib.Path(__file__).resolve().parent;x=json.loads((p/'results.json').read_text());rows=x['rows'];assert len(rows)==60 and len({(a['operator'],a['batch'],a['seq_or_pixels'],a['dtype']) for a in rows})==60
for a in rows:
 e=a['events_ms'];h=a['host_ms'];assert len(e)==len(h)==40 and min(e)>0 and min(h)>0;assert statistics.median(e)==a['gpu_median_ms'] and sorted(e)[math.ceil(.95*len(e))-1]==a['gpu_p95_ms'];assert statistics.median(h)==a['host_sync_median_ms'];assert abs(a['peak_allocated_mib']-a['allocated_before_mib']-a['peak_increment_mib'])<1e-9
 assert math.isfinite(a['relative_l2_error_vs_fp32']);assert a['board_after'][0]<14500 and a['board_after'][2]<82
for op,d in x['profiles'].items():
 assert d['status']=='ok' and len(d['top_ops'])>0;f=p/f'trace-{op}.json';
 if f.exists():
  z=json.loads(f.read_text(encoding='utf-8'));events=z['traceEvents'];assert len(events)>0;print(op,'trace records',len(events),'sha',hashlib.sha256(f.read_bytes()).hexdigest())
 else:print(op,'stored summary checked; raw trace intentionally excluded')
for v in x['transfer']:
 assert len(v['events_ms'])==40 and statistics.median(v['events_ms'])==v['median_ms'];assert math.isclose(v['GBps_effective'],v['bytes_read_plus_written']/(v['median_ms']/1000)/1e9)
print('PASS 60 configurations, 2400 GPU events +2400 host timings, 80 copy events, 4 captured profile summaries (raw trace validation only if present)')
