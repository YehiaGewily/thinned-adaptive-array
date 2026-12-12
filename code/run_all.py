"""Run the whole project: validation -> thinning -> MVDR nulling.
Usage:  python run_all.py      (needs numpy, scipy, matplotlib, cvxpy)"""
import runpy
from pathlib import Path

here = Path(__file__).resolve().parent
for step in ("step1_validate.py", "step2_thinning.py", "step3_mvdr.py"):
    print(f"\n=== {step} ===")
    runpy.run_path(str(here / step), run_name="__main__")
