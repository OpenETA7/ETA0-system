"""Validate the pinned hardware library without modifying its working tree."""
import subprocess
from piper_bridge import PINNED_REVISION


def verify_source(source):
    revision = subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
    if revision != PINNED_REVISION:
        raise ValueError('Piper hardware source revision mismatch: '+revision)
    dirty = subprocess.check_output(['git','-C',str(source),'status','--porcelain','--untracked-files=no'],text=True)
    if dirty.strip():
        raise ValueError('Piper hardware source has tracked modifications')
