# Diffusion policy on the real Franka demos: data spec for training on the HPC

Goal: one multi-task, language-conditioned diffusion policy on the 6 real tasks, trained exactly like the Isaac DP
(`safe_rl_symbolic`, `data/dp/isaac_pose_mt.json`, PACS's robomimic DP), so that `csafe/dp.py DiffusionPolicy` loads it
unchanged and the robot side can run it like the BAKU policy.

## Source data (HPC)

`/l/users/ali.abouzeid/BAKU-franka/expert_demos/`

- `franka_6task_export/<episode>/`: the raw episodes, 260 in total.
  - Episodes per task: task1 40, task2 40, task3 40, task4 50, task5 50, task6 40.
  - Contents of each episode folder:
    - `episode.json`: `task` (the instruction), `success`, `fps` (~30), `cameras`.
    - `cam_1_color.mp4`: the **wrist** camera, 640x480.
    - `cam_2_color.mp4`: the **static** camera, 640x480.
    - `lowdim.npz`, one row per robot sample (~30 Hz):
      - `t`: (T,) float64.
      - `ee_pos`: (T,3), m, base frame; this is the TCP, libfranka `O_T_EE`.
      - `ee_quat`: (T,4), ordered **x y z w**.
      - `ee_rotvec`: (T,3).
      - `q`: (T,7).
      - `gripper_width`: (T,), m.
      - `gripper_open`: (T,), 1 open, 0 closed.
      - `action`: (T,7), the TeleMoMa action as executed (see below).
      - `telemoma_action`: (T,7).
      - `delta_pose`: (T,6).
      - `movement_enabled`: (T,) bool.
      - `frame_cam_1`, `frame_cam_2`: (T,) int, the video frame index of this sample.
      - `frame_skew_ms_cam_*`.
- `franka_6task/dataset.json`: the episode list the BAKU policies were trained on, under `tasks.<name>.episodes`.
  **Use exactly these episodes**, so that DP and BAKU see the same demos.
- `franka_6task/<task>.pkl`: the same episodes in BAKU's format (128x128, 10 Hz, trimmed). Use them only for checking;
  build the DP data from the export.

## Episode processing (same as BAKU's `baku/franka/build_dataset.py`, so both policies see the same samples)

1. **Trim:** keep from the first `movement_enabled` sample minus 0.5 s to the last one plus 0.5 s.
2. **10 Hz:** keep every 3rd sample of the trimmed range (`keep[::3]`).
3. **Images:** for each kept sample, decode frame `frame_cam_2[i]` of `cam_2_color.mp4` as `table_cam` and frame
   `frame_cam_1[i]` of `cam_1_color.mp4` as `wrist_cam`. Resize the **whole** 640x480 image to 84x84 (a plain resize, no
   crop; BAKU's `resize` spec). Store as RGB uint8.

## The robomimic HDF5 (one file per task, same layout as `data/dp/isaac_<task>.hdf5`)

```
data                       attrs: env_args = '{"env_name": "franka_<task>", "type": 2, "env_kwargs": {}}', total = <sum of T>
data/demo_<k>              attrs: num_samples = T
data/demo_<k>/actions          (T, 7) float32 in [-1, 1]
data/demo_<k>/obs/robot_obs    (T, 9) float32
data/demo_<k>/obs/table_cam    (T, 84, 84, 3) uint8   static camera (cam_2)
data/demo_<k>/obs/wrist_cam    (T, 84, 84, 3) uint8   wrist camera (cam_1)
data/demo_<k>/rewards          (T,) float32   0, 1 at the last step
data/demo_<k>/dones            (T,) float32   0, 1 at the last step
```

- **`robot_obs` (9)**, the same as the Isaac DP:
  - `ee_pos` (3);
  - the hand orientation as a quaternion **w x y z**. The npz stores x y z w, so reorder it.
  - the two finger joints, each `gripper_width / 2`.
  - No joint angles. The user decided this on 2026-11-25: after a detour, the elbow is in postures the demos never
    show.
- **`actions` (7):** the npz `action` at each kept sample, **unchanged** for the 6 pose dimensions. robomimic's DP here
  has `action_config.normalization = None` and `clip_sample = True`, so actions must be in [-1, 1].
  - TeleMoMa already clips them to [-1, 1]. Over all 260 episodes (driven samples, 96k), the max |a| is 1.0 and the
    p99 |a| is 0.08 / 0.17 / 0.11 (position) and 0.41 / 0.61 / 0.43 (rotation).
  - Convention: `[dx dy dz]` = target − current position (m), base frame. `[droll dpitch dyaw]` = scipy xyz Euler
    angles of R_target R_currentᵀ (rad).
  - Gripper: the npz has 1 = open, 0 = closed. Store **+1 = open, −1 = closed**, as the Isaac DP does.
  - These are the same actions BAKU was trained on, so the robot executes the DP's output the way it executes BAKU's
    (`gamepad_teleop --input policy`: twist = 5 × action, capped). Only the gripper is mapped back (> 0 → open).
- **Language:** the task's instruction (`episode.json` `task`) goes into the multitask config's `lang` per dataset. The
  CLIP embedding is computed by robomimic, as for Isaac.

## Training

- **Dataset tool:** write a new `tools/franka_dataset.py` modelled on `tools/isaac_dataset.py`. Use its
  `multitask_config(...)` with `['robot_obs']` and `['table_cam', 'wrist_cam']`. It writes `data/dp/franka_<task>.hdf5`
  and `data/dp/franka_6task_mt.json`.
- **Settings:** the same as `isaac_pose_mt.json`, changing only `data` and the output name:
  - UNet [256, 512, 1024];
  - DDPM with 100 steps;
  - observation horizon 2, action horizon 2, prediction horizon 16; `seq_length` 16, `frame_stack` 2;
  - ResNet18ConvFiLM;
  - batch 100;
  - 100 epochs × 1000 batches.
- **Command:**
  `python vendor/pacs-robomimic/robomimic/scripts/train.py --config data/dp/franka_6task_mt.json` (same environment as
  the Isaac DP). Output: `data/dp/franka_6task_mt/<time>/models/model_epoch_<n>.pth`.
- **Check before training:**
  - one demo's `table_cam`/`wrist_cam` frames saved as PNG: the static view and the wrist view, not swapped;
  - `robot_obs[:, 3:7]` has unit norm;
  - the action histograms after scaling;
  - per task: the demo count matches `dataset.json`.
