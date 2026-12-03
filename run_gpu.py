"""run_gpu.py -- runs the ARGUS measurement scripts on a CUDA device with the laptop's code.

The files in src/ are byte-for-byte copies of the laptop's scripts. This wrapper changes only
where the work runs:
  * the detector (built and pruned on the CPU exactly as on the laptop), the frames and the
    targets are moved to the GPU;
  * the Windows frame paths stored in the index files are mapped to this bundle;
  * the PGD start point is drawn from the CPU generator, as in the laptop run, then moved.
The RPN/ROI sampling inside the detector's training loss draws from the CUDA generator, so
GPU rows are statistically equivalent to CPU rows, not bit-identical. The notebook measures
the difference on one finished laptop row before the other jobs start.

Usage: python run_gpu.py rcm3   --workload coco --n 100 --strong --only ... --res high --threads 2
       python run_gpu.py screen --workload kitti --n 60 --threads 2
       python run_gpu.py patch  --workload kitti --threads 2
Results go to $ARGUS_RES (journals are resumable exactly as on the laptop)."""
import argparse
import inspect
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
os.environ.setdefault("TORCH_HOME", os.path.join(HERE, "weights"))

import torch  # noqa: E402

import measure_rcm2 as M2  # noqa: E402
import measure_rcm3 as R3  # noqa: E402
import measure_patch as MP  # noqa: E402
import measure_verification as MV  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CPU_START = ("torch.zeros_like(x).uniform_(-eps, eps)",
             "torch.zeros_like(x, device='cpu').uniform_(-eps, eps).to(x.device)")


def _resource(mod, name, old, new):
    """Recompile one function of a module with a single, asserted text substitution."""
    src = inspect.getsource(getattr(mod, name))
    assert src.count(old) == 1, (mod.__name__, name)
    exec(compile(src.replace(old, new), mod.__file__, "exec"), mod.__dict__)


def _local(path):
    if os.path.exists(path):
        return path
    p = path.replace("\\", "/")
    k = p.rfind("/data/")
    return os.path.join(R3.DATA, *p[k + 6:].split("/")) if k >= 0 else path


_resource(M2, "pgd", *CPU_START)
_resource(MV, "joint_pgd", *CPU_START)

_build, _load, _targets, _paste = M2.build, R3.load, R3.targets, MP.paste


def build(base, sparsity):
    return _build(base, sparsity).to(DEV)


def load(rec, rel):
    x, s = _load(dict(rec, file=_local(rec["file"])), rel)
    return x.to(DEV), s


def targets(rec, s, shape, cls):
    t = _targets(rec, s, shape, cls)
    return None if t is None else {k: v.to(DEV) for k, v in t.items()}


def paste(x, patch, yx):
    return _paste(x, patch.to(x.device), yx)


M2.build, R3.load, R3.targets, MP.paste = build, load, targets, paste


def main():
    job, rest = sys.argv[1], sys.argv[2:]
    print("device:", DEV, torch.cuda.get_device_name(DEV) if DEV.type == "cuda" else "",
          "| results:", R3.RESULTS, flush=True)
    if job == "rcm3":
        sys.argv = ["measure_rcm3.py"] + rest
        R3.main()
    elif job == "patch":
        sys.argv = ["measure_patch.py"] + rest
        MP.main()
    elif job == "adaptive":
        import measure_adaptive as MA
        sys.argv = ["measure_adaptive.py"] + rest
        MA.main()
    elif job == "screen":
        ap = argparse.ArgumentParser()
        ap.add_argument("--workload", required=True)
        ap.add_argument("--n", type=int, default=60)
        ap.add_argument("--threads", type=int, default=2)
        a = ap.parse_args(rest)
        torch.set_num_threads(a.threads)
        MV.screen_rows(a.workload, a.n)
    else:
        raise SystemExit("job must be rcm3, adaptive, screen or patch")


if __name__ == "__main__":
    main()
