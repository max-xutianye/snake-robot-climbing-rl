"""Optional demo; --fixed runs F0, --render opens MuJoCo's passive viewer.

AI-assisted submission-copy change: optional display only; headless default retained.
"""
import argparse
import json
from .validate import run_episode

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fixed',action='store_true')
    p.add_argument('--render',action='store_true',help='Optional MuJoCo viewer; requires a working display/OpenGL')
    a=p.parse_args()
    result=run_episode(fixed=a.fixed,render=a.render)
    print(json.dumps(result,indent=2))
    return 0 if result['success'] and result['valid'] else 1

if __name__=='__main__':raise SystemExit(main())
