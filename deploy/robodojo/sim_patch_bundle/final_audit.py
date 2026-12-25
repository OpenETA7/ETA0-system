import pathlib,hashlib,subprocess,json,collections,tarfile,statistics,re
from pathlib import Path
root=Path.cwd()
rows=json.loads(Path('TRAJECTORIES.json').read_text())['episodes']
assert len(rows)==42 and set((x['task'],x['seed']) for x in rows)==set(tuple(pair) for pair in json.load(open('PLAN.json'))['pairs'])
assert all(r['state']=='ok' and r['upper'] and r['lower'] and r['plan']=='upper_vlm' and not r['issues'] for r in rows)
audit=[]
errors=collections.Counter()
for r in rows:
 p=Path(r['dir'])
 d=json.loads((p/'SUMMARY.json').read_text())
 f=p/d['episode_id']
 files=list(sorted(f.glob('obs-*')))
 v=p/'trajectory.mp4'
 data=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,codec_name,nb_read_frames','-of','json',str(v)]))['streams'][0]
 assert int(data['nb_read_frames'])==len(files)==r['observations'] and data['codec_name']=='h264'
 assert d['layout_name']==r['task']+'_'+str(r['seed'])+'.json' and d['layout']==r['seed']
 assert hashlib.sha256((p/'layout.json').read_bytes()).hexdigest()==r['layout_hash']
 assert (p/'substeps.jsonl').stat().st_size>0 and r['substeps']>0
 for line in (f/'events.jsonl').read_text().splitlines():
    e=json.loads(line)
    if e['event']=='rejection':
        msg=e.get('error','')
        errors[re.sub(r'\d+(\.\d+)?','#',msg)[:100]]+=1
 audit.append({**r,'layout_filename':d['layout_name'],'first_rgb_sha256':hashlib.sha256((files[0]/'external.png').read_bytes()).hexdigest(),'video_sha256':hashlib.sha256(v.read_bytes()).hexdigest(),'video_bytes':v.stat().st_size,'video_stream':data,'finished_at':d['finished_at'],'started_at':d['started_at'],'budget':d['budget']})
out=Path('verified-replays-v1.tar.gz')
with tarfile.open(out,'x:gz',compresslevel=2) as tar:
 for r in rows:
    p=Path(r['dir'])
    for name in ('trajectory.mp4','SUMMARY.json','substeps.jsonl','layout.json','policy.jsonl','START.json'):
        tar.add(p/name)
    tar.add(next(p.glob('*/events.jsonl')),arcname=str(p/'events.jsonl'))
 for name in ('TRAJECTORIES.json','SUCCESSES.json','PLAN.json','PROGRESS.json'):
    tar.add(name)
print('Archive',out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest())
print('Frames',sum(r['observations'] for r in audit),'Errors',errors.most_common(7))
with open('verified-audit-v1.json','x') as f:json.dump(audit,f,indent=2)
