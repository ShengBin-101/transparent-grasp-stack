# Where to continue

What this release leaves open, and what was tried and set aside. Each point names the files in this
repository that show it.

## Open problems

1. **Side views are out of the arm's reach.** In the side-view check the planner found a grasp the arm
   could reach from home on 1 of the 6 trial objects, the cardboard box, and on none of the transparent
   ones. Of the 37 candidates it checked, 19 met a joint limit and 17 came too close to the table, the
   scene or the object. The translucent mug had no grasp narrow enough for the gripper. The side-view
   trials were not run. (`trials/v2_capture_check.csv`, `trials/view_debug/results/plan_v2check.json`)
2. **Repaired depth adds a false surface where the camera reads nothing.** At oblique views ReMake fills
   the unread pixels with depth that stands more than 40 mm above the table, away from the object: a
   median of 17,808 such points per frame at the 47° view for BASELINE and 17,600 for ADAPTED, against
   503 in the raw depth. Filling only inside the transparency mask, now the default, brings this to about
   500, but on those six frames the planner found a feasible grasp on 0 or 1, against 4 with the raw
   depth. (`trials/view_debug/`; `analyse.py` rebuilds the tables from the shipped replay summaries)
3. **The two ReMake conditions are one attempt apart.** At the top-down view ADAPTED held 7 of 12
   attempts on transparent objects and BASELINE 8 of 12, with three attempts per object and condition.
   (`trials/trial_runs.csv`, `trials/trial_totals.py`)
4. **The released weights were trained without the flip fix.** ReMake's training code flips each sample
   but not the depth prior's input, so on 75 % of samples the prior sees a mirrored scene. The patch's
   `align_rel_aug` fixes this. It is off by default, and none of the four released weight sets turns it
   on. (`training/README.md`, `training/results/*/config.yaml`)
5. **The segmenter has seen only TransCG.** Its IoU is 0.887 on TransCG and 0.814 and 0.742 on
   ClearGrasp's real test and validation images. With its mask, grown 5 px, ReMake's error is 14.4 mm,
   against 11.2 mm with the dataset's own mask. On the rig sample `samples/rig_mug_box` it also marks
   the opaque box as transparent. (`segmenter/README.md`, `eval/reference.json`, `samples/README.md`)
6. **One camera, one platform.** The camera launch file supports only the L515, which is discontinued.
   The x86_64 build path is written but has never been run. Only the depth step has a plug-in slot, and
   `trials/paired_replay.py` does not take plug-in methods yet. ([README](../README.md#known-limits),
   [`DEVELOPING.md`](DEVELOPING.md#5-limits))
7. **Translucent rims are placed too low.** On tape-measured frames from the rig, every model places the
   translucent mug's rim 47–57 mm too low ([README](../README.md#depth-completion)). One of these frames
   ships as `samples/rig_mug_box`, with the rim tape-measured at 110 mm.

## Tried and set aside

- **Radar fusion.** The project began as fusion of a 60 GHz mmWave radar with the RGB-D camera. The
  radar's antenna array was too small to separate neighbouring objects, so the project moved to learned
  depth completion ([README](../README.md#depth-completion)). The radar's driver and processing, and the
  data of three of its figures, are in [xwr_raw_ros](https://github.com/ShengBin-101/xwr_raw_ros).
- **SAM 3's text-prompted mask.** BASELINE takes its mask from SAM 3 with the prompt "transparent
  object". On the benchmark, with the prompt "transparent object or bottle", that kind of mask raises
  ReMake's error from 11.2 to 28.9 mm. ADAPTED uses this project's segmenter instead (14.4 mm).
  (`eval/README.md`, `eval/reference.json`, the release asset `sam3_masks_text.zip`)
- **ReMake's depth in every unread pixel.** The top-down trials ran with it, where it touched about 0.2 %
  of each frame. At oblique views it made the false surface of open problem 2, so ADAPTED and BASELINE
  now fill only inside the transparency mask. The replay's `*-FULL-FILL` conditions keep the old rule.
  (`trials/README.md`, `docs/REFERENCE.md`)
- **Narrower approach cones.** SBG's grasps are kept to a cone about "down", 30° in the trials.
  `sbg.launch.py`'s `picking20` and `picking15` profiles narrow it to 20° and 15°. SBG's grasp counts at
  all three on 24 replayed frames are in `trials/paired_replay/cone_20261104.csv`.
