"""Runs all experiments in chunks of replicates.  usage: batch.py jobs.txt processes

Every line of jobs.txt is a command of the form  script out.npz [more arguments]; relative paths refer to the
folder of this script. A chunk whose output file exists is skipped, so that a stopped batch continues where it
ended."""
import sys, os, subprocess, time
from concurrent.futures import ThreadPoolExecutor
here = os.path.dirname(os.path.abspath(__file__))
jobs = [l.rstrip("\n").split("\t") for l in open(sys.argv[1]) if l.strip()]
os.chdir(here)
t0 = time.time()
done = [0]
env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")


def go(job):
    out = next(a for a in job if a.endswith(".npz") or a.endswith(".csv"))
    tmp = f"{out[:-4]}.{os.getpid()}.part{out[-4:]}"
    if not os.path.exists(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        r = subprocess.run([sys.executable, *[tmp if a == out else a for a in job]], cwd=here, env=env,
            capture_output=True, text=True)
        open(out[:-4]+".log", "w").write(r.stdout+r.stderr)
        if r.returncode == 0 and os.path.exists(tmp):
            os.replace(tmp, out)
        else:
            print("FAILED", job, r.stderr[-300:], flush=True)
    done[0] += 1
    if done[0] % 20 == 0 or done[0] == len(jobs):
        print(f"{done[0]}/{len(jobs)} chunks, {time.time()-t0:.0f}s", flush=True)
with ThreadPoolExecutor(int(sys.argv[2])) as ex:
    list(ex.map(go, jobs))
