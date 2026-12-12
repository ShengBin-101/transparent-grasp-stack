"""The stage contract (ros/remake_grasp/remake_grasp/pipeline/interfaces.py) against the code and real files.

    python3 tests/test_interfaces.py                        # the samples
    RG_RUNS=runs/trial python3 tests/test_interfaces.py     # also every archived run there

1. Real files fit the contract: every shipped sample, and the archived runs in RG_RUNS if set.
2. The checks catch known mistakes (a bool mask, depth in metres, a grasp without tcp_m, ...).
3. The tables agree with the code: every stage in STAGES has a module serving /live_pipeline/<stage>, every file a
   stage writes is in FILES, and every file a stage reads is written by an earlier stage.
4. Every depth method in methods/depth/ has load() and run(), and run() on a sample returns depth that fits.
5. The stage tables in docs/DEVELOPING.md match interfaces.py (scripts/make_stage_tables.py --check).
Needs numpy and OpenCV only (no ROS, robot or GPU), unless a depth method itself needs more.
"""
import importlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "ros/remake_grasp/remake_grasp"
sys.path.insert(0, str(ROOT / "ros/remake_grasp"))
from remake_grasp.pipeline import interfaces as I  # noqa: E402

fail = []


def ck(name, ok, detail=""):
    print("  %s  %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "  -- %s" % (detail,)))
    if not ok:
        fail.append(name)


def unpack(sample):
    live = Path(tempfile.mkdtemp(prefix="contract_"))
    subprocess.run([sys.executable, str(ROOT / "scripts/make_sample.py"), str(sample), "--unpack", str(live)],
                   check=True, capture_output=True)
    return live


# --- 1. real files fit the contract ---------------------------------------------------------------
samples = sorted(p for p in (ROOT / "samples").iterdir() if (p / "sample.json").exists())
lives = {s.name: unpack(s) for s in samples}
for name, live in lives.items():
    problems = I.check_live_dir(live)
    ck(f"sample {name}: its files fit the contract", not problems, problems[:3])
if os.environ.get("RG_RUNS"):
    runs = sorted(p for p in Path(os.environ["RG_RUNS"]).iterdir() if (p / "rgb.png").exists())
    bad = {r.name: p for r in runs if (p := I.check_live_dir(r))}
    ck(f"{len(runs)} archived runs in RG_RUNS fit the contract", runs and not bad, list(bad.items())[:2])

# --- 2. the checks catch known mistakes -------------------------------------------------------------
hw = (720, 1280)
eye = np.eye(3).tolist()
MISTAKES = {
    "a bool mask": ("seg_masks.npy", np.zeros(hw, bool)),
    "a mask at half size": ("seg_masks.npy", np.zeros((360, 640), np.int32)),
    "negative labels": ("sam3_masks.npy", np.full(hw, -1, np.int32)),
    "depth in metres": ("remake_depth_mm.npy", np.full(hw, 0.45, np.float32)),
    "depth as float64": ("depth_aligned_mm.npy", np.zeros(hw, np.float64)),
    "depth with NaN": ("remake_depth_mm.npy", np.full(hw, np.nan, np.float32)),
    "a coverage map as uint8": ("depth_coverage.npy", np.zeros(hw, np.uint8)),
    "K of the wrong shape": ("color_intrinsics.npy", np.zeros(4)),
    "grasps not in a list": ("grasps_sbg.json", [1, 2]),
    "a grasp without tcp_m": ("grasps_sbg.json", {"grasps": [{"rotation": eye, "width_m": 0.05}]}),
    "a grasp with a zero jaw column": ("grasps_sbg.json", {"grasps": [
        {"tcp_m": [0, 0, 0.4], "rotation": [[1, 0, 0], [0, 0, 0], [0, 0, 1]], "width_m": 0.05}]}),
    "a grasp with NaN in its rotation": ("grasps_sbg.json", {"grasps": [
        {"tcp_m": [0, 0, 0.4], "rotation": [[float("nan")] * 3] * 3, "width_m": 0.05}]}),
    "a width in millimetres": ("grasps_sbg.json", {"grasps": [{"tcp_m": [0, 0, 0.4], "rotation": eye, "width_m": 46.5}]}),
}
for label, (name, value) in MISTAKES.items():
    problems = I.check_file(name, value, hw)
    ck(f"caught: {label} ({problems[0] if problems else 'not caught'})", bool(problems))

# --- 3. the tables agree with the code --------------------------------------------------------------
sources = {p.name: p.read_text() for d in ("stages", "pipeline") for p in (PKG / d).glob("*.py")}
for stage in I.STAGES:
    served = stage == "capture" or any(f'"/live_pipeline/{stage}"' in s for s in sources.values()) or \
        (stage == "depth_remake" and 'f"/live_pipeline/{self.stage}"' in sources.get("plugin.py", ""))
    ck(f"stage {stage}: a module serves /live_pipeline/{stage}", served)
written, order_ok = set(), []
for stage, (reads, writes) in I.STAGES.items():
    missing = [w for w in writes if w not in I.FILES]
    ck(f"stage {stage}: every file it writes is described in FILES", not missing, missing)
    for r in reads:
        if not any(alt in written for alt in r.split("|")):
            order_ok.append((stage, r))
    written |= set(writes)
ck("every file a stage reads is written by an earlier stage", not order_ok, order_ok)

# --- 4. every depth method follows its contract --------------------------------------------------------
sample = "three_transparent" if "three_transparent" in lives else next(iter(lives))
live = lives[sample]
bgr, depth = I.load(live / "rgb.png"), I.load(live / "depth_aligned_mm.npy")
K = I.load(live / "color_intrinsics.npy").astype(np.float32)
mfile = next((live / m for m in ("seg_masks.npy", "sam3_masks.npy") if (live / m).exists()), None)
mask = (I.load(mfile) > 0) if mfile else np.zeros(depth.shape, bool)
methods = sorted(p.stem for p in (PKG / "methods/depth").glob("*.py") if p.stem != "__init__")
ck("methods/depth/ holds at least one method", bool(methods), methods)
for name in methods:
    try:
        mod = importlib.import_module(f"remake_grasp.methods.depth.{name}")
        if not (callable(getattr(mod, "load", None)) and callable(getattr(mod, "run", None))):
            ck(f"depth method {name}: has load() and run()", False, "missing load() or run()")
            continue
        out = mod.run(mod.load({}), bgr.copy(), depth.copy(), K.copy(), mask.copy())
        problems = I.check_file("remake_depth_mm.npy", out, depth.shape)
        ck(f"depth method {name}: run() on sample {sample} returns depth that fits", not problems, problems[:2])
    except Exception as e:  # noqa: BLE001
        ck(f"depth method {name}: loads and runs", False, f"{type(e).__name__}: {e}")

# --- 5. the developer guide's tables match the contract ---------------------------------------------
r = subprocess.run([sys.executable, str(ROOT / "scripts/make_stage_tables.py"), "--check"], capture_output=True, text=True)
ck("docs/DEVELOPING.md's stage tables match pipeline/interfaces.py", r.returncode == 0, r.stdout.strip())

print("\nFAILED: " + ", ".join(fail) if fail else "\nall passed")
sys.exit(1 if fail else 0)
