# Training: the ReMake fine-tunes

ADAPTED's depth-completion weights, `L_combo_both`, are ReMake's released checkpoint fine-tuned for six
more epochs with three changes to its training, and taken at epoch 43. This folder holds what is needed
to check and re-run that work: the code changes as one patch against public ReMake, and for each of the
four ReMake weight sets this release ships, its config, where its checkpoint came from, and its scores.

The weights themselves are in `checkpoints/` (`scripts/get_checkpoints.sh`). The transparency
segmenter's training code and its numbers are in [`segmenter/`](../segmenter/README.md).

## The four weight sets

| Weights | What it is | Trained on | Checkpoint |
|---|---|---|---|
| `official` | the authors' release, epoch 39 (BASELINE) | (the authors') | as released |
| `A_ft` | the control: six more epochs (39 to 45) with nothing changed | all 34,191 TransCG training frames, not seeded | the last epoch, 45 |
| `G_maskdrop` | six more epochs with mask dropout | 30,963 frames (the 8 held-out scenes removed), seed 1234 | lowest held-out masked RMSE, epoch 45 |
| **`L_combo_both`** | six more epochs with depth blanking, mask dropout and the prior's colour fix (ADAPTED) | 30,963 frames, seed 1234 | lowest held-out masked RMSE, epoch 43 |

Masked RMSE in mm, and concavity, on the 1,177-frame TransCG test subset (`eval/sample_list.json`), by the
mask ReMake is given ([`eval/README.md`](../eval/README.md) explains the conditions and re-runs them):

| Weights | dataset mask | sensor blanked | no mask | SAM box | segmenter, +5 px |
|---|---|---|---|---|---|
| `official` | 11.2 / 89 % | 25.9 / 34 % | 46.4 / 84 % | | 14.4 / 82 % |
| `A_ft` | 11.8 / 87 % | 26.1 / 32 % | 43.6 / 82 % | 27.0 / 76 % | |
| `G_maskdrop` | 11.1 / 87 % | 26.8 / 32 % | **17.0** / 66 % | 23.1 / 79 % | 13.3 / 82 % |
| **`L_combo_both`** | 12.2 / 87 % | **16.2** / 89 % | **18.8** / 63 % | 24.1 / 76 % | 14.2 / 76 % |

Between two seeds of one recipe of an earlier network this project trained (its records are not in this
release) the masked RMSE moved 0.2 to 0.3 mm and concavity 5 points, so
differences under 2 mm are read as ties. The rows come from `results/<weights>/masked_rmse*.txt` and
`concavity*.txt`.

## How each checkpoint was judged

The pass rules were written before each run; G_maskdrop's and L_combo_both's are in their configs' headers.

- **`A_ft`** had to stay within about 1 mm of the authors' release on the dataset mask: 11.8 against 11.2 mm.
- **`G_maskdrop`** had to score under 30 mm with no mask (17.0: pass) and under 22 mm on SAM's box masks
  (23.1: missed by 1.1 mm), while staying within 1 mm of `A_ft` on the dataset mask (11.1: held).
- **`L_combo_both`** had to keep both gains at once: sensor blanked at most 17.6 mm (2 mm above a
  blanking-only fine-tune's 15.6 mm, whose weights are not released) and no mask at most 19.0 mm
  (`G_maskdrop` + 2 mm), SAM box at most 24.1 mm (`G_maskdrop` + 1 mm), and the dataset mask at most
  12.8 mm (`A_ft` + 1 mm). It met all four (16.2, 18.8, 24.1, 12.2), and became ADAPTED's weights.

Two points limit what these comparisons show:

- **`A_ft` differs from the others in three ways.** It trained on all training frames, was not seeded,
  and is scored at its last epoch, with an earlier version of the training code than the patch rebuilds.
  Each comparison with it is of one run each. Its training log is `results/A_ft/train_A_ft.log`.
- **The held-out scenes are not unseen by the starting weights.** Every fine-tune starts from the
  released checkpoint, which per the ReMake paper was trained on the whole training split. The
  held-out pass picks an epoch. It is not a clean validation score.

## The changes in the patch

`remake_training_changes.patch` holds every training-code change, as a `git diff` against ReMake
`4f56814` (14 files). For this release its comments, one help text and one local variable's name were reworded; what it does is as trained. The settings below are opt-in and off by default, so an unchanged config trains as
upstream does.

| Setting | What it does | Used by |
|---|---|---|
| `p_blank_in_mask` | with this probability, removes the sensor depth inside the transparent mask, so the network must fill the region from colour and the prior | L_combo_both (0.5) |
| `p_mask_none`, `p_mask_erode`, `p_mask_dilate` | gives the network no mask, a shrunk mask or a grown mask (3 to 15 px), so it copes with an imperfect segmenter | G_maskdrop, L_combo_both (0.25 / 0.15 / 0.15) |
| `rel_rgb_fix` | feeds the Depth Anything prior RGB; upstream feeds it BGR | L_combo_both |
| `trainer.val_list` | the held-out pass: the 8 scenes in [`segmenter/val_list.json`](../segmenter/val_list.json) (3,228 frames) are removed from training, and the epoch with the lowest masked RMSE on 600 of their frames (every 5th) is kept | G_maskdrop, L_combo_both |
| `--seed` | seeds torch, numpy and `random` (cuDNN is not pinned unless `--strict-determinism`) | G_maskdrop, L_combo_both |

The patch also carries options none of these weights use (other loss terms and weights, an uncertainty
head, training on one camera, extra test conditions and training regions); they are off by default. One
of them, `align_rel_aug`, fixes a bug in upstream's training: it flips each sample but not the prior's
input, so on 75 % of samples the prior sees a mirrored scene.

## Re-running a fine-tune

On a CUDA machine with 24 GB (the runs used an RTX 3090, Python 3.12.3 and torch 2.10.0+cu126). A
six-epoch fine-tune took about 9 hours.

```bash
REPO=/path/to/transparent-grasp-stack
git clone https://github.com/ChengYaofeng/ReMake.git remake && cd remake
git checkout 4f568148c8421544136bf49bb941149e0c990a34
git apply "$REPO/training/remake_training_changes.patch"
# environment: ReMake's own instructions (env.yaml)
mkdir -p ../eval/subset datasets/transcg checkpoints
cp "$REPO/segmenter/val_list.json" ../eval/subset/             # the configs read ../eval/subset/val_list.json
ln -s /path/to/transcg datasets/transcg/transcg                 # TransCG (graspnet.net/transcg): metadata.json, scene1/, ...
cp "$REPO/checkpoints/depth_anything_v2_vits.pth" checkpoints/  # the prior's weights

RUN=L_combo_both
cp "$REPO/training/results/$RUN/config.yaml" configs/train/exp_$RUN.yaml
mkdir -p results/$RUN && cp "$REPO/checkpoints/remake_official.tar" results/$RUN/checkpoint.tar
python main.py -m train -c configs/train/exp_$RUN.yaml --reldepth_model depthanything \
    --logname $RUN --expname $RUN --seed 1234
```

A fine-tune resumes from the checkpoint copied into `results/<run>/checkpoint.tar` (epoch 39) and stops
at the config's `max_epoch`. The trainer writes `results/<run>/checkpoint<N>.tar` whenever the held-out
score improves, and its log ends with `Min val masked RMSE: ... in epoch N`, the epoch to score. Because
cuDNN is not pinned, a re-run should match the record within the noise above, not bit for bit (no
fine-tune was re-run for this release).

To score a checkpoint, use `eval/predict_transcg.py --checkpoint <file>` (add `--rel-rgb-fix` for
L_combo_both), then `eval/score.py` ([`eval/README.md`](../eval/README.md)).

## What `results/<weights>/` holds

`config.yaml` (what was trained, with its pass rules in the header; `official` has none),
`provenance.txt` (the scored checkpoint: how it was chosen, the seed and the starting checkpoint's md5),
and the score files `masked_rmse*.txt` and `concavity*.txt`; `A_ft` also has its training log. Weights
and records of other runs, per-frame predictions and other training logs are not in this release.
