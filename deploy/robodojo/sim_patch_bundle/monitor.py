"""Index actual completed episodes. Run under system Python in the run directory."""
import fcntl, json, time, os, subprocess, sys, hashlib, collections
from pathlib import Path
root=Path.cwd()
pairs=json.loads(Path('PLAN.json').read_text())['pairs']
assert len(pairs)==42 and len(set(map(tuple,pairs)))==42

def save(path,obj):
    p=Path(path)
    temp=p.with_suffix('.tmp-'+str(os.getpid()))
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
    temp.replace(p)

def read(p):
    try:return json.loads(p.read_text())
    except (FileNotFoundError,ValueError):return {}

def records(p):
    if not p.is_file():return []
    out=[]
    for l in p.read_text().splitlines():
        try:out.append(json.loads(l))
        except ValueError:pass
    return out

def encode(folder,out,n):
    tmp=out.with_suffix('.partial.mp4')
    inputs=[]
    for name in ['external','wrist_raw']:
        inputs+=['-threads','1','-framerate','2','-pattern_type','glob','-i',str(folder/'obs-*'/(name+'.png'))]
    cmd=['ffmpeg','-y','-nostdin','-loglevel','error',*inputs,'-filter_complex_threads','1',
         '-filter_complex','[0:v][1:v]hstack=inputs=2','-pix_fmt','yuv420p','-c:v','libx264',
         '-threads','2','-preset','veryfast','-crf','19','-movflags','+faststart',str(tmp)]
    subprocess.run(cmd,check=True,timeout=180)
    count=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=nb_frames','-of','csv=p=0',str(tmp)],timeout=30)
    if int(count)!=n:raise ValueError('video length mismatch')
    tmp.replace(out)

def inspect(task,seed,make):
    p=Path('ep_%s_s%d'%(task,seed))
    folder=p/('%s--arm3_event_dual_reset--s%d'%(task,seed))
    row={'task':task,'seed':seed,'dir':p.name,'state':'pending'}
    if not p.exists():return row
    d=read(p/'SUMMARY.json')
    events=records(folder/'events.jsonl')
    calls=records(p/'policy.jsonl')
    row.update(state='running',upper=sum(c['role']=='upper' for c in calls),lower=sum(c['role']=='lower' for c in calls),
               macros=sum(e['event'] in ('execution','override_execution') for e in events),
               transport=len(records(p/'transport-errors.jsonl')),plan=next((e['source'] for e in events if e['event']=='turn0_plan'),None))
    route=next((e for e in events if e['event']=='routing'),None)
    edge=next((e for e in events if e['event']=='old_budget_boundary'),None)
    row.update(route=route,edge=edge,home=next((e['requires_return_to_origin'] for e in events if e['event']=='turn0_plan'),None),
               rejects=sum(e['event']=='rejection' for e in events),
               latest_score=next((e['feedback']['steps'][-1]['receipt']['native_score'] for e in reversed(events) if 'feedback' in e),None))
    row.update(refinements=sum(e['event']=='motion_refined' for e in events),
               blocked=sum(e['event']=='blocked_recovery' for e in events),
               phase_held=sum(e['event']=='phase_held' for e in events),
               zero=sum(e['feedback']['steps'][-1]['receipt'].get('substeps_executed')==0 for e in events if 'feedback' in e))
    if not d:return row
    row.update(reason=d.get('reason') or d.get('error_type'),layout=d.get('layout'),layout_hash=d.get('layout_sha256'),gpu=d.get('gpu'),
               score=d.get('native_score'),native_success=d.get('native_success'),terminal=d.get('native_terminal'),seconds=d.get('elapsed_total_s'))
    if d.get('status')!='ok':
        row['state']='timeout' if d.get('status')=='timeout' else 'invalid'
        return row
    problems=[]
    fixed=True
    if not route or (route['key']==task)!=fixed or route['home_prompt']!=read(root.parent/'home42.json')[task]:problems.append('routing')
    if row['plan']!='upper_vlm' or not row['lower']:problems.append('policy')
    if read(root.parent/'layouts.json')[p.name]!=d.get('layout_sha256'):problems.append('source_hash')
    if row['upper']>16 or row['lower']>300 or row['macros']>200:problems.append('overrun')
    row['subgoals']=d['subgoals_completed']
    row['gain']=d['native_score']-edge['native_score'] if edge else None
    if not row['upper'] or row['transport']:problems.append('transport')
    if d.get('layout')!=seed or not (p/'layout.json').exists() or hashlib.sha256((p/'layout.json').read_bytes()).hexdigest()!=d.get('layout_sha256'):problems.append('layout')
    if not events or events[-1]['event']!='episode_finished' or not read(folder/'RESULT.json'):problems.append('result')
    frames=sorted(folder.glob('obs-*'))
    row['observations']=len(frames)
    steps=records(p/'substeps.jsonl')
    row['substeps']=len(steps)
    if len(frames)<row['macros']+1 or row['macros']!=d['budget']['physical_macros']:problems.append('observations')
    if d.get('frames_executed',0)>0 and not steps:problems.append('substeps')
    if row['upper']!=d['budget']['upper_calls'] or row['lower']!=d['budget']['lower_calls']:problems.append('calls')
    if d.get('reason')=='wall_budget' or 'wall' in str(row['reason']):row['wall_limit']=True
    video=p/'trajectory.mp4'
    if not video.exists() and make and frames:
        try:
            for f in frames:
                for name in ('state.json','external.png','wrist_raw.png','wrist_overlay.png','depth.npz','overlay.json','camera_calibration.json'):
                    if not (f/name).stat().st_size:raise ValueError('empty '+name)
            encode(folder,video,len(frames))
        except Exception as exc:print('video error',p,type(exc).__name__,str(exc)[:140],file=sys.stderr,flush=True)
    row.update(state='invalid' if problems else 'ok',issues=problems,video=str(video) if video.is_file() else None)
    return row

def scan(make):
    rows=[inspect(t,s,make) for t,s in pairs]
    agg=collections.Counter(r['state'] for r in rows)
    valid=[r for r in rows if r['state']=='ok']
    wins=[r for r in valid if r['native_success']]
    summary=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),planned=len(rows),counts=agg,
        finished=sum(agg[k] for k in ('ok','timeout','invalid')),native_wins=len(wins),tasks_won=len(set(r['task'] for r in wins)),
        native_terminals=sum(bool(r['terminal']) for r in valid),wall_limits=sum(bool(r.get('wall_limit')) for r in valid),
        videos=sum(bool(r.get('video')) for r in rows),calls={k:sum(r.get(k,0) for r in rows) for k in ['upper','lower','transport']},
        success_dirs=[r['dir'] for r in wins],active=read(Path('PROGRESS.json')).get('active',{}))
    data={'summary':summary,'episodes':rows}
    if make:
        save('TRAJECTORIES.json',data)
        save('SUCCESSES.json',wins)
    return data

if __name__=='__main__':
    if '--watch' in sys.argv:
        lock=open('media.lock','a')
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            d=scan(True)['summary']
            print(json.dumps(d),flush=True)
            if (d['finished']==42 and d['videos']==d['counts'].get('ok',0)) or Path('STOP_MEDIA').exists():break
            time.sleep(60)
    else:
        print(json.dumps(scan('--encode' in sys.argv)))
