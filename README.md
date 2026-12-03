# Soccer Player Detection, Tracking and Behavior Analysis

A multi-object tracking pipeline for broadcast soccer videos (SoccerNet): it detects players, tracks them across frames while keeping consistent identities, and estimates how many players are inside given regions of the pitch in every frame.

Developed for the **Artificial Vision** course contest, MSc in Computer Engineering, University of Salerno (A.Y. 2025-2026).

## Pipeline

1. **Detection:** YOLO11-L fine-tuned on SoccerNet Tracking, converted to YOLO format with temporal subsampling, trained at 1920 px with a high box-regression weight for tight bounding boxes
2. **Tracking:** BoT-SORT (BoxMOT) with global motion compensation (sparse optical flow) and appearance-based re-identification with **OSNet-AIN**; thresholds tuned for long occlusions (`configs/botsort.yaml`)
3. **Trajectory refinement:** gap interpolation and Gaussian smoothing of the tracks
4. **Behavior analysis:** players are assigned to the regions of interest using the bottom-center of their bounding box, and the per-frame count is written for each region

## Results

**Detector** (validation set): precision 0.958, recall 0.946, mAP50 0.979, mAP50-95 0.672. Training curves are in `results/detector_training/`.

**Tracking** on the SoccerNet test sequences:

| HOTA | HOTA@0.5 | DetA | AssA | DetPr | AssPr | LocA |
|---|---|---|---|---|---|---|
| 65.18 | 76.96 | 71.63 | 59.43 | 82.48 | 82.14 | 85.38 |

**Contest evaluation** on the simulation videos: HOTA@0.5 71.74%, nMAE 0.956, **PTBS 1.67** (Player Tracking and Behavior Score, the contest's main metric combining tracking accuracy and counting error).

## Repository structure

```
soccernet_tracking.ipynb          # Full pipeline: dataset conversion, training, tracking, behavior analysis
configs/botsort.yaml              # Tracker configuration
results/detector_training/        # YOLO training log, arguments and curves
```

## Running

Main dependencies: `ultralytics`, `boxmot`, `SoccerNet`, `opencv-python`, `scipy`, `pandas`, `torch`.

- **Dataset:** SoccerNet Tracking, downloadable from the [SoccerNet website](https://www.soccer-net.org/) after accepting its terms; expected under `./dataset/` (`train/`, `test/`, `challenge/`)
- **Detector weights:** the fine-tuned YOLO11-L weights are not included in this repository; the notebook can retrain the detector from the pre-trained `yolo11l.pt`
- **ReID weights:** `osnet_ain_x1_0_msmt17.pt` is a public pre-trained model, downloaded automatically by BoxMOT if not present

## Note on evaluation

The contest evaluation tools (simulator and evaluation helper, run on the instructors' test videos) were provided for the course and are not included in this repository. The notebook still loads them if present and otherwise skips the final contest evaluation.

## Team

Maurizio Iandolo · Raffaele Calabrese
