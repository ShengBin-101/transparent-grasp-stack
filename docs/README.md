# docs

A map of every guide in this repository, and where to start.

## Where to start

1. The [README](../README.md): what the project is, its results, and the quick start. The offline demo
   (`scripts/demo_offline.sh all`) checks the set-up with no camera or robot.
2. [`DEVELOPING.md`](DEVELOPING.md), sections 1 to 3: how a run flows through the pipeline, where the code
   is, and what each step reads and writes.
3. [`CONTINUING.md`](CONTINUING.md): what is still open, and what was tried and set aside.
4. The guide for your task ([by task](#by-task), below). [`REFERENCE.md`](REFERENCE.md) is the lookup for
   commands and settings throughout.

## Use the system

| Guide | What it covers |
|---|---|
| [`REFERENCE.md`](REFERENCE.md) | every command, setting, container option and output file, connecting the NUC, and troubleshooting |
| [`nuc/`](../nuc/README.md) | the arm's computer: set-up, the network, sessions, running without the robot, and the planner and controllers in detail |
| [`tools/hand_eye/`](../tools/hand_eye/README.md) | calibrating where the camera sits on the gripper, needed on a new rig |
| [`checkpoints/`](../checkpoints/README.md) | the weights: where each comes from, and their checksums |
| [`samples/`](../samples/README.md) | the four recorded captures for the offline demo, and what each should give |

## Change the system

| Guide | What it covers |
|---|---|
| [`DEVELOPING.md`](DEVELOPING.md) | how the pipeline is built, what each step reads and writes, and how to change a setting, try other weights or a new depth method, and replace or add a step |
| [`tests/`](../tests/README.md) | every test, what it checks and what it needs |
| [`training/`](../training/README.md) | how the ReMake fine-tunes were trained, and how to re-run one |
| [`segmenter/`](../segmenter/README.md) | the transparency segmenter: model, training and evaluation |
| [`third_party/`](../third_party/README.md) | the upstream code (ReMake, SBG, SAM 3, PEGG-Net), pinned and unchanged |

## Results and what is next

| Guide | What it covers |
|---|---|
| [the dissertation](https://github.com/ShengBin-101/transparent-grasp-stack/releases/download/v1.0/dissertation.pdf) | the full account: the radar study, related work, the methods and every result (a release asset, 75 pages) |
| [`REPRODUCE.md`](REPRODUCE.md) | how to reproduce each result, which file each number comes from, and what the release cannot reproduce |
| [`eval/`](../eval/README.md) | the TransCG benchmark: test subset, conditions and scoring |
| [`trials/`](../trials/README.md) | the robot trials: every attempt, the analysis and the paired replay |
| [`CONTINUING.md`](CONTINUING.md) | open problems, and what was tried and set aside |

## By task

| To | Read |
|---|---|
| try a new depth method | `DEVELOPING.md` 4.3, then `eval/` to score it on the benchmark, and `trials/` to compare it on the trial frames (add it as a condition of the paired replay) |
| retrain ReMake or the segmenter | `training/`, `segmenter/` |
| work on the planner or the arm | `nuc/` |
| set up another rig | `nuc/` section 6.9, then `tools/hand_eye/` |
| check a change | `DEVELOPING.md` 4.6, `tests/` |

Licences: [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md). The project page's source: [`page/`](../page/README.md).
