# robot-policy-training
A research project: fine-tune `lerobot/smolvla_base` (SmolVLA, via Hugging Face LeRobot **v0.7.0**) so an SO-101 arm traces a **circle vs. square** selected only by the language instruction, with **constant black cameras** (no visual information)

## Create Python environment
- Install python 3 if needed.
- Create environment with 

```bash
python3 -m venv robot-policy-training-env
```

Use environment
```bash
source robot-policy-training-env/bin/activate
```

## Install Lerobot Python library
```bash
pip install "lerobot[training,smolvla,dataset_viz]"
```

## Fetch SmolVLA model weights 
```bash
hf download lerobot/smolvla_base \
  --local-dir ./checkpoints/smolvla_base
```

## Fetch LIBERO dataset (LeRobot format, stored in repo)
```bash
mkdir -p ./datasets/libero
hf download lerobot/libero \
  --repo-type dataset \
  --local-dir ./datasets/libero
```

## Inspect raw LIBERO frame (no policy)
```bash
# Inspect only
python3 scripts/inspect_libero_frame.py --frame-index 0

# Save images
python3 scripts/inspect_libero_frame.py --frame-index 1 --print-values --save-images ./outputs/frame1_images
```

## Single inference smoke test (using the base model)
```bash
source robot-policy-training-env/bin/activate
python3 scripts/smolvla_infer_one.py
```
Optional: `--frame-index 42` or `--device cpu`

## Synthetic inference (no dataset, using base model)
Black 256×256 cameras, 6-D state, custom language:
```bash
python3 scripts/smolvla_infer_synthetic.py
python3 scripts/smolvla_infer_synthetic.py --task "Open the drawer" --state 0 0 0 0 0 0 --seed 0
```

## Build SO-101 shape-tracing dataset (IK JSON → LeRobot)

Convert MoveIt IK exports (`joint_chunk` in JSON from `so101_ws/scripts/circle_ik_trajectory.py`) into a local LeRobot dataset for SmolVLA fine-tuning. Defaults match `smolvla_base`: 6-D state/action, three 256×256 constant cameras, fps 30 (same as `play_vla_actions.py`).

```bash
source robot-policy-training-env/bin/activate

# One circle episode → ../artifacts/datasets/shape_tracing_v1
python3 scripts/json_to_lerobot_dataset.py --overwrite

# Feasibility gate: same demo stored as many episodes (N = episode copies, not waypoint count)
python3 scripts/json_to_lerobot_dataset.py --overwrite --duplicate-episodes 100

# Multiple trajectories. Default is 50 episodes per JSON file. 
python3 scripts/json_to_lerobot_dataset.py --overwrite \
  --input ../so101_ws/experimental_results/circle_ik_chunk_50.json \
  --input ../so101_ws/experimental_results/square_ik_chunk_50.json \
  --root ../artifacts/datasets/shape_tracing_v2 \
  --repo-id local/shape_tracing_v2 \
  --fps 30
```

## Train model
Train (fine tune) on the result:

```bash
lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --policy.push_to_hub=false \
  --dataset.repo_id=local/shape_tracing_v2 \
  --dataset.root=../artifacts/datasets/shape_tracing_v2 \
  --batch_size=8 \
  --steps=2000 \
  --output_dir=outputs/train/so101_smolvla_shape_v2 \
  --policy.device=cuda
```

`smolvla_base` sets `push_to_hub=true`; without `--policy.push_to_hub=false` you must pass `--policy.repo_id=<hf_user>/<model_name>` or training fails at validate time.

## Synthetic inference (fine-tuned circle checkpoint)

Black cameras, circle start pose, and training task text — loads `outputs/train/.../checkpoints/last/pretrained_model` by default:

```bash
python3 scripts/smolvla_infer_finetuned.py

# Custom natural-language instruction (--task); default is 'Move the gripper in a circle'
python3 scripts/smolvla_infer_finetuned.py --task "Move the gripper in a circle"
python3 scripts/smolvla_infer_finetuned.py --task "Trace a circle"
python3 scripts/smolvla_infer_finetuned.py --task "Move the gripper in a square"   # prompt-switch test

# Compare 50-step chunk to IK reference. Explicit checkpoint
python3 scripts/smolvla_infer_finetuned.py \
  --checkpoint outputs/train/so101_smolvla_shape_v2/checkpoints/last/pretrained_model \
  --task "Move the gripper in a square" \
  --compare-ik-json ../so101_ws/experimental_results/square_ik_chunk_50.json

# Explicit checkpoint / seed
python3 scripts/smolvla_infer_finetuned.py \
  --checkpoint outputs/train/so101_smolvla_circle_gate/checkpoints/002000/pretrained_model \
  --seed 0
```

This run was trained only on `"Move the gripper in a circle"`; other `--task` strings are for checking whether the policy still follows the circle from the same start pose.

GPU timing notes: [Geforce_RTX_3060_12_GB_GDDDR6.md](./Geforce_RTX_3060_12_GB_GDDDR6.md).