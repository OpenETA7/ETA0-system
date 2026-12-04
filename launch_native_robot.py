"""Launch one explicitly requested robot task with pinned ETA0/DeepSeek roles."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from piper_run import validate_model_roles
from robot_adapters.source import verify_source


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--robot',required=True,choices=('01','02','03','05'))
    p.add_argument('--execute',action='store_true',required=True)
    a=p.parse_args()
    root=Path(__file__).resolve().parent
    home=Path.home()
    source=home/'sxli/Stage2-piper-eta0-native'
    verify_source(source)
    lower=home/'.config/eta0/executor-native.json'
    upper=home/'.config/kimi-k3/deepseek-fallback.json'
    validate_model_roles(json.loads(lower.read_text()),json.loads(upper.read_text()))
    lock=(home/'.config/eta0/native-launch.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try: args=path.read_bytes().split(b'\0')
        except OSError: continue
        if args and b'python' in args[0] and any(Path(x.decode()).name in
            ('real_rollout.py','eta0_run.py','piper_run.py') for x in args[1:] if x):
            raise RuntimeError('Existing task process '+path.parent.name+'; refusing duplicate launch')
    task=(root/f'configs/robots/robot{a.robot}.task.txt').read_text()
    config=root/f'configs/piper_robot{a.robot}_native.json'
    run=root/'outputs'/('eta0-deepseek-robot'+a.robot+'-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
    run.mkdir(parents=True,exist_ok=False)
    command=[sys.executable,'eta0_run.py','--backend','piper','--source',str(source),
        '--config',str(config),'--task',task,'--output',str(run/'request'),
        '--execute','--mode','request','--no-clarify','--rewrite',
        '--executor-client',str(lower),'--upper-config',str(upper),
        '--max-calls','80','--max-actions','80','--max-attempts','1',
        '--max-tokens','32768','--review-every','5','--max-upper-calls','24',
        '--wall-seconds','7200','--upper-seconds','1800','--stop-file',str(run/'STOP')]
    env=dict(os.environ,READY_POSE='off',ETA0_SELECTION_REVIEW='0',PYTHONUNBUFFERED='1')
    with (run/'run.log').open('w') as log:
        proc=subprocess.Popen(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,
                              stdin=subprocess.DEVNULL,start_new_session=True)
    (run/'task.pid').write_text(str(proc.pid)+'\n')
    (run/'launch.json').write_text(json.dumps({'robot':a.robot,'pid':proc.pid,'command':command,
        'executor':'eta0-system-fullmix-2500','upper':'deepseek-v4.1-flash-1017',
        'max_turns':80,'review_every':5},indent=2,ensure_ascii=False)+'\n')
    Path(f'/tmp/robot{a.robot}_eta0_native_current').write_text(str(run)+'\n')
    print(json.dumps({'robot':a.robot,'run':str(run),'pid':proc.pid}))


if __name__=='__main__':
    main()
