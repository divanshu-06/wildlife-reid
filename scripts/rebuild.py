"""Full V3 -> V5 -> V8 rebuild from the raw competition features.

Usage:
    python scripts/rebuild.py <DATA_DIR> <SIFT_DIR> <CACHE_DIR> <OUTPUT_DIR>

DATA_DIR  : folder with train.csv, test.csv, sample_submission.csv, miewid_ids.csv, miewid_features.npy
SIFT_DIR  : folder with the supplied SIFT train parts and test archive
CACHE_DIR : scratch folder (needs ~10 GB on the first run)
OUTPUT_DIR: receives submission_v3.csv, submission_v5.csv and submission_v8.csv
"""
from pathlib import Path
import os, subprocess, sys
root=Path(__file__).resolve().parent.parent  # repository root
data,sift,cache,output=map(lambda p:Path(p).resolve(),sys.argv[1:5])
cache.mkdir(exist_ok=True,parents=True)
def run(name,args,blas,omp):
    env=dict(os.environ, OPENBLAS_NUM_THREADS=str(blas),MKL_NUM_THREADS=str(blas),OMP_NUM_THREADS=str(omp))
    subprocess.run([sys.executable,str(root/"src"/name),*map(str,args)],check=True,env=env)
common=["--data",data,"--cache",cache,"--stage","test"]
run("run_sift.py",["--data",data,"--sift-dir",sift,"--cache",cache,"--output",cache/"baseline","--stage","final","--config",root/"configs/sift_selection.json","--workers",4],3,2)
run("visual_kernel.py",["--data",data,"--store",cache/"store","--output",cache/"visual"],2,2)
run("match_graph_features.py",[*common,"--old",cache,"--features-only"],3,2)
run("sift_pairs.py",["--store",cache/"store","--cache",cache/"pairs","--pairs",cache/"test/graph/geometry_pairs.npy","--workers",4],1,1)
run("match_graph_model.py",[*common,"--old",cache],2,3)
run("kernel_witness.py",common,2,2)
# The historical V5/V8 reranker used a separate graph fit with a single-threaded projection.
late=["--data",data,"--cache",cache/"rerank","--old",cache,"--stage","test"]
run("match_graph_features.py",[*late,"--features-only"],1,1)
run("sift_pairs.py",["--store",cache/"store","--cache",cache/"pairs","--pairs",cache/"rerank/test/graph/geometry_pairs.npy","--workers",4],1,1)
run("match_graph_model.py",late,2,2)
run("finish.py",[data,cache,output],1,1)
