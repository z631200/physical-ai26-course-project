"""P5-W paired evaluation. Reuse frozen A5 checks."""
from pathlib import Path
import sys
import argparse
sys.path.insert(0, str(Path(__file__).resolve().parent))
from p5_check import WS, REPO, p3c, p15, read_run, match, paired

MODELS = dict(v5='cup_v5_eval', hybrid='cup_p5a_hybrid_r1', weighted='cup_p5a_hybrid_r1')
BASE = REPO/'outputs/p5/w'

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['w'], required=True)
    parser.add_argument('--seed', type=int, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--validate-only', choices=MODELS)
    mode.add_argument('--verify', action='store_true', help='Recompute and compare archived results in memory or temporary files')
    args = parser.parse_args()
    p3c.SEED, p3c.N = args.seed, 50
    runs = {}
    for name, store in MODELS.items():
        if args.validate_only and name != args.validate_only:
            continue
        runs[name] = read_run(BASE, name, store, args.seed)
        print(name, 'validated', sum(r['status']=='succeeded' for r in runs[name][1]), '/50')
    if not args.validate_only:
        from p5w_analysis import analyse
        analyse(runs, args.seed, args.verify)

if __name__ == '__main__':
    main()
