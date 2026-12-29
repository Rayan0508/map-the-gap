from pathlib import Path as _P
import os as _os, sys as _sys
_ROOT = _P(__file__).resolve().parents[2]
_HERE = _P(__file__).resolve().parent
_OUT = _ROOT / "results/transfer_and_source"
_OUT.mkdir(parents=True, exist_ok=True)
_sys.path.insert(0, str(_ROOT / "src"))
_sys.path.insert(0, str(_HERE))
_os.chdir(_OUT)
from pathlib import Path
import sys
d=sys.argv[1]
b=int(sys.argv[2])
assert b in (0,10)
src=(_HERE / 'evaluate.py').read_text()
src=src[:src.index('for d in sys.argv[1:]')]
src=src.replace('range(20)',f'range({b},{b+10})').replace('==840','==420')
src=src.replace("d+'-transfer.jsonl'",f"'{d}-{b}-transfer.jsonl'").replace("d+'-test.npz'",f"'{d}-{b}-test.npz'")
exec(compile(src, 'evaluate.py','exec'))
evaluate(d)
print('done')
