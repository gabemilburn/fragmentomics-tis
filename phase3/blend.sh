#!/bin/bash
# ./blend.sh member... : print dev inner/outer-0 accuracy of an equal-weight blend of stored dev predictions
cd "$(dirname "$0")"
../.venv/bin/python -W ignore -m p3.cli blend _ "$@" | ../.venv/bin/python -c "import sys,json; r=json.loads(sys.stdin.read()); print(f\"{100*r['inner_acc']:.1f} ll {r['inner_logloss']:.3f} | outer0 {100*r['outer0_acc']:.1f} | {r['kind'][6:]}\")"
