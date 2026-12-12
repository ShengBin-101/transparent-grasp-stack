"""The documentation against the repository: what a reader is told to open or run exists.

    python3 tests/test_docs.py            # needs only Python; no ROS, robot, GPU or network

1. Links: every relative link in a Markdown file resolves, and its #anchor is a heading of the target.
2. Paths: every repository path written in backticks in a Markdown file exists (generated outputs, such as
   runs/ or data/, and placeholders like <run> are skipped).
3. Commands: every `python3 x.py` and `bash x.sh` / `./x.sh` a Markdown file shows names a real script,
   and every --flag given to a Python script is one its argument parser declares.
4. Names: `ros2 run` / `ros2 launch` / `rosrun` / `roslaunch` targets, the rg-* aliases, PIPELINE and
   PROFILE values, and the weight files named under checkpoints/ exist where the code defines them.
5. Wording: no IMPROVED (the condition is ADAPTED), no amendment IDs, no dates in prose outside the few
   places listed below where they are data, and "glass" only for real glass.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", "third_party", "runs", "data", "datasets", "logs", "build", "install", "log", "node_modules"}
fail = []


def ck(name, ok, detail=""):
    print("  %s  %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "  -- %s" % (detail,)))
    if not ok:
        fail.append(name)


def files(*suffixes):
    for p in sorted(ROOT.rglob("*")):
        rel = p.relative_to(ROOT)
        if p.is_file() and not (set(rel.parts[:-1]) & SKIP_DIRS) and p.suffix in suffixes:
            yield p


def rel(p):
    return str(p.relative_to(ROOT))


MD = list(files(".md"))
GENERATED = ("runs/", "data/", "datasets/", "logs/", "../runs/", "../eval/subset", "remake/", "configs/",
             "results/", "eval/subset", "/", "~", "../datasets", "checkpoints/remake", "build/", "devel/",
             "transcg/", "local_libfranka")
# Names the docs discuss that are not files of this repository: upstream franka_ros files, and an example
# of a file the developer guide tells you to write.
NOT_HERE = {"cartesian_impedance_example_controller.launch", "interactive_marker.py", "stages/grasps_rerank.py"}


def slug(heading):
    """GitHub's anchor for a heading."""
    s = re.sub(r"[`*_\[\]()]", "", heading.strip().lower())
    s = re.sub(r"[^\w\- ]", "", s)
    return s.replace(" ", "-")


def anchors(md):
    return {slug(m.group(1)) for m in re.finditer(r"^#+\s+(.+)$", md.read_text(), re.M)}


# --- 1. links ---------------------------------------------------------------------------------------------
broken = []
for md in MD:
    for m in re.finditer(r"\]\(([^)\s]+)\)", md.read_text()):
        target = m.group(1)
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        path, _, frag = target.partition("#")
        dest = (md.parent / path).resolve() if path else md
        if not dest.exists():
            broken.append(f"{rel(md)}: {target}")
        elif frag and dest.suffix == ".md" and frag not in anchors(dest):
            broken.append(f"{rel(md)}: {target} (no such heading)")
ck(f"links: every relative link in {len(MD)} Markdown files resolves", not broken, broken[:8])

# --- 2. paths in backticks -----------------------------------------------------------------------------------
PATHLIKE = re.compile(r"\.(py|sh|md|yaml|yml|launch|json|csv|txt|patch|cff|html|jpg|png|npz)$")


def resolve(token, base):
    """True if token names a file or folder, from the repository root or from the document's folder."""
    t = token.rstrip("/.,:;")
    for start in (ROOT, base, ROOT / "ros/remake_grasp", ROOT / "ros/remake_grasp/remake_grasp", ROOT / "nuc",
                  ROOT / "nuc/src/fr3_pose_commander", ROOT / "nuc/src/fr3_position_control", ROOT / "trials",
                  ROOT / "tools/hand_eye"):
        if (start / t).exists():
            return True
    if "/" not in t:     # a bare file name: anywhere in the repository
        return any(p.name == t for p in ROOT.rglob(t) if not (set(p.relative_to(ROOT).parts) & SKIP_DIRS))
    return False


missing = []
UPSTREAM_PATHS = ("THIRD_PARTY_NOTICES.md",)   # it names files inside the upstream repositories
for md in MD:
    if rel(md) in UPSTREAM_PATHS:
        continue
    text = re.sub(r"```.*?```", "", md.read_text(), flags=re.S)           # code blocks are checked in 3
    for m in re.finditer(r"`([^`\s]+)`", text):
        t = m.group(1)
        if any(c in t for c in "<>*{}$|=") or "..." in t or "://" in t or t.startswith(GENERATED) \
                or t.startswith(("-", "http")) or t in NOT_HERE or re.fullmatch(r"[\w.-]+/", t):
            continue
        if t.startswith(("third_party/remake/", "third_party/sbg/", "third_party/sam3/")):
            continue                                                       # submodules, not checked out here
        # a path (with "/"), or a bare name of a program or document; bare data names such as
        # grasps_sbg.json are files the pipeline writes at run time
        if ("/" in t and (PATHLIKE.search(t) or t.endswith("/"))) or re.search(r"^[\w.-]+\.(py|sh|launch|md)$", t):
            if not resolve(t, md.parent):
                missing.append(f"{rel(md)}: {t}")
ck("paths: every repository path in backticks exists", not missing, missing[:12])

# --- 3. commands ------------------------------------------------------------------------------------------------
def declared_flags(script):
    src = script.read_text(errors="replace")
    return set(re.findall(r"""["'](--[\w-]+)["']""", src))


bad_cmd = []
EXTERNAL = {"main.py"}    # ReMake's own entry point, run inside its checkout (training/README.md)
CMD = re.compile(r"(?:python3?\s+(?:-\w\s+)*|bash\s+|(?<![\w/.])\./)([\w./-]+\.(?:py|sh))([^\n`|;&#]*)")
for md in MD:
    for m in CMD.finditer(md.read_text()):
        script, args = m.group(1), m.group(2)
        if script.startswith(GENERATED) or "<" in script or script in EXTERNAL:
            continue
        path = next((s / script for s in (md.parent, ROOT, ROOT / "nuc") if (s / script).is_file()), None)
        if path is None:
            bad_cmd.append(f"{rel(md)}: {script} not found")
            continue
        if path.suffix == ".py":
            known = declared_flags(path)
            for flag in re.findall(r"(?<![\w-])(--[a-z][\w-]*)", args):
                if flag not in known and flag != "--help":
                    bad_cmd.append(f"{rel(md)}: {script} {flag} is not one of its flags")
ck("commands: every documented script exists and takes the flags shown", not bad_cmd, bad_cmd[:10])

# --- 4. names ---------------------------------------------------------------------------------------------------
everything = "\n".join(p.read_text(errors="replace") for p in MD)
problems = []
exes = {p.name for p in (ROOT / "ros/remake_grasp/bin").iterdir()}
for x in set(re.findall(r"ros2 run remake_grasp ([\w-]+)", everything)):
    if x not in exes:
        problems.append(f"ros2 run remake_grasp {x}: no such executable in bin/")
for x in set(re.findall(r"ros2 launch remake_grasp ([\w.]+)", everything)):
    if not (ROOT / "ros/remake_grasp/launch" / x).exists():
        problems.append(f"ros2 launch remake_grasp {x}: no such launch file")
for x in set(re.findall(r"roslaunch fr3_pose_commander ([\w.]+)", everything)):
    if not (ROOT / "nuc/src/fr3_pose_commander/launch" / x).exists():
        problems.append(f"roslaunch fr3_pose_commander {x}: no such launch file")
for x in set(re.findall(r"rosrun fr3_pose_commander ([\w.]+)", everything)):
    if not (ROOT / "nuc/src/fr3_pose_commander/scripts" / x).exists():
        problems.append(f"rosrun fr3_pose_commander {x}: no such script")
aliases = set(re.findall(r"^alias (rg-[\w-]+)=", (ROOT / "docker/env.sh").read_text(), re.M))
for x in set(re.findall(r"`(rg-[\w-]+)", everything)):
    if x not in aliases:
        problems.append(f"{x}: no such alias in docker/env.sh")
presets = set(re.findall(r"^(\w+):", (ROOT / "ros/remake_grasp/config/presets.yaml").read_text(), re.M))
for x in set(re.findall(r"PIPELINE=(\w+)", everything)):
    if x not in presets:
        problems.append(f"PIPELINE={x}: not a preset in config/presets.yaml")
profiles = set(re.findall(r'^\s+"(\w+)": \{"approach_cone_deg"', (ROOT / "ros/remake_grasp/launch/sbg.launch.py").read_text(), re.M))
for x in set(re.findall(r"PROFILE=(\w+)", everything)):
    if x not in profiles:
        problems.append(f"PROFILE={x}: not a profile in sbg.launch.py")
weights = {line.split()[-1].lstrip("*") for line in (ROOT / "checkpoints/SHA256SUMS").read_text().split("\n") if line.strip()}
for x in set(re.findall(r"(?<![\"'])checkpoints/([\w.-]+\.(?:tar|pth|pt))\b", everything)) | \
        set(re.findall(r"`(\w+_checkpoint\d+\.tar)`", everything)):
    if x not in weights:
        problems.append(f"{x}: not in checkpoints/SHA256SUMS")
ck("names: executables, launch files, aliases, presets, profiles and weights exist", not problems, problems[:10])

# --- 5. wording -------------------------------------------------------------------------------------------------
TEXT = [p for p in files(".md", ".py", ".sh", ".yaml", ".launch", ".html", ".txt", ".patch", ".cff", ".json", ".csv")
        if rel(p) != "tests/test_docs.py" and "page/static/viewer" not in rel(p)]
# Dates are data in these places: run, file and asset names (8-digit stamps are not matched), the training
# runs' recorded start/finish/scoring times, the calibration switch in run_export and its test, and the page
# template's version.
DATE_OK = ("training/results/", "ros/remake_grasp/remake_grasp/tools/run_export.py", "tests/test_run_export.py",
           "THIRD_PARTY_NOTICES.md", "CITATION.cff", "nuc/patches/", "trials/trial_runs.csv", "trials/trial_schedule.csv",
           "trials/paired_replay/", "trials/view_debug/results/", "trials/v2_capture_check.csv", "eval/sample_list.json")
DATE = re.compile(r"\b20\d\d-[01]\d-[0-3]\d\b|\b\d{1,2} (Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w* 20\d\d\b")
# "glass" only for real glass: the glass cup, glass as a material, a drinking glass in a width test. The
# replay records keep their recorded column names (executable_on_glass), and TransCG names its objects.
GLASS_OK_PHRASE = re.compile(r"glass cups?|glass and (clear )?plastic|through glass|behind a glass|the glass itself"
                             r"|_on_glass|_glass_mask|\bglass = |glass is |, glass\)|rigid block, glass", re.I)
GLASS_OK_FILES = ("eval/measure_concavity.py",)
hits = {"IMPROVED": [], "amendment IDs": [], "dates in prose": [], "glass for non-glass": []}
for p in TEXT:
    for n, line in enumerate(p.read_text(errors="replace").split("\n"), 1):
        where = f"{rel(p)}:{n}"
        if re.search(r"\bimproved\b", line, re.I):
            hits["IMPROVED"].append(where)
        if re.search(r"\b(amendment\s+A\d+|A1\d)\b", line) and "stall_test" not in rel(p):
            hits["amendment IDs"].append(where)
        if DATE.search(line) and not rel(p).startswith(DATE_OK):
            hits["dates in prose"].append(where)
        if re.search(r"\bglass(es)?\b", GLASS_OK_PHRASE.sub("", line), re.I) and rel(p) not in GLASS_OK_FILES \
                and not rel(p).endswith(".csv"):
            hits["glass for non-glass"].append(where)
for kind, where in hits.items():
    ck(f"wording: no {kind}", not where, where[:8])

print("\nFAILED: " + ", ".join(fail) if fail else "\nall passed")
sys.exit(1 if fail else 0)
