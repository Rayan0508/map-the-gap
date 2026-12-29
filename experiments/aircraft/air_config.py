import sys
from pathlib import Path
import runpy
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import common
task="aircraft"
C=100
B=[2,5,10,25]
common.TASKS[task]=dict(data=task,classes=list(range(C)),n_aux=50,n_val=0,n_test=None,
                        n_real=5,budgets=B,post_n=25)
if __name__=="__main__":
    script=sys.argv[1]
    assert script in {"features","generate","clip_gen","merge_gen","run_syn"}
    sys.argv=[str(ROOT / f"src/{script}.py")]+sys.argv[2:]
    runpy.run_path(sys.argv[0],run_name="__main__")
