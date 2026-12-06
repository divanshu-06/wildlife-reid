"""Reproduce the SIFT experiment or only its verified final submission."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from sift_store import build


def numerical_script(name,args,counts):
    blas,omp=counts
    override=os.environ.get("REID_THREADS")
    env=dict(os.environ,OPENBLAS_NUM_THREADS=override or str(blas),MKL_NUM_THREADS=override or str(blas),
             OMP_NUM_THREADS=override or str(omp))
    subprocess.run([sys.executable,str(Path(__file__).with_name(name)),*map(str,args)],check=True,env=env)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",required=True)
    p.add_argument("--sift-dir",required=True,help="Directory containing SIFT NPZs or the numbered training parts.")
    p.add_argument("--cache",default="sift_cache")
    p.add_argument("--output",default="output")
    p.add_argument("--stage",choices=["all","tune","audit","final"],default="all")
    p.add_argument("--config",help="Frozen SIFT settings for a stand-alone audit or final run")
    p.add_argument("--workers",type=int,default=6)
    a=p.parse_args()
    cache=Path(a.cache)
    store=build(a.data,a.sift_dir,cache/"store")
    # Reference thread budgets for the recorded runs; separate processes apply BLAS
    # settings before loading NumPy. Pair workers each use a single BLAS thread.
    budgets={"tune":((5,3),(3,3)), "audit":((3,2),(4,3)), "final":((3,2),(3,2))}
    stages=["tune","audit","final"] if a.stage=="all" else [a.stage]
    for stage in stages:
        features,learners=budgets[stage]
        numerical_script("sift_episodes.py",["--data",a.data,"--store",store.path,"--cache",cache/"ep","--stage",stage],features)
        numerical_script("sift_pairs.py",["--store",store.path,"--cache",cache/"pairs","--pairs",
                         cache/"ep"/(stage+"_pairs.npy"),"--workers",a.workers],(1,1))
        options=["--data",a.data,"--cache",cache,"--stage",stage,"--output",a.output]
        if a.config and a.stage!="all":
            options.extend(["--config",a.config])
        numerical_script("sift_evaluation.py",options,learners)


if __name__=="__main__":
    main()
