# When we don't see the same picture.

Training a vision-language **speaker** to describe images so that a **listener with impaired vision** can still identify them.

Each sample is a two-image reference game:

1. **Agent 1 (speaker)** sees two images and is asked to describe the first one (the target) so it can be told apart from the second (the distractor).
2. **Agent 2 (listener)** sees *distorted* versions of both images, in random order, together with the speaker's description, and picks which one was described. The distortion simulates a visual impairment: central scotoma, blur or grayscale.
3. The speaker is rewarded when the listener picks correctly. Only the speaker is trained, with LoRA. The listener stays frozen.

The speaker can be trained with **GRPO**, **KTO** or **PPO**. By default, both agents are `Qwen/Qwen2.5-VL-7B-Instruct`.

---

## Repository structure

```
.
├── train_grpo.py            # Train the speaker with GRPO
├── train_grpo_sigmoid.py    # GRPO variant with a sigmoid-shaped loss instead of hard clipping
├── train_kto.py             # Train the speaker with KTO
├── train_ppo.py             # Train the speaker with PPO
├── evaluate.py              # Evaluate a series of checkpoints (any training method)
├── evaluate_kto.py          # Evaluate a single checkpoint through the KTO trainer
├── evaluate_ppo.py          # Evaluate a single PPO checkpoint
│
├── dataset/
│   ├── scene_image_dataset.py  # SceneImageDataset: loads images + scene metadata from a dataset root
│   ├── communicate.py          # Visual distortions + AdaptiveCommunicationDataset (builds the reference game)
│   ├── collate.py              # Batches samples into speaker prompts (used by all scripts except PPO training)
│   └── collate_ppo.py          # Collate function used by PPO training
│
├── trainers/
│   ├── custom_grpo_trainer.py          # GRPO trainer: speaker generates, listener scores
│   ├── custom_grpo_trainer_sigmoid.py  # Same, for the sigmoid GRPO variant
│   ├── custom_kto_trainer.py           # KTO trainer: listener success labels completions desirable/undesirable
│   ├── custom_ppo_trainer.py           # PPO trainer
│   ├── custom_ppo_trainer_eval.py      # PPO evaluation trainer
│   ├── custom_eval_trainer.py          # CustomEval: generation + listener accuracy, used by evaluate.py
│   └── utils.py                        # Listener querying and reward functions shared by the trainers
│
├── models/
│   ├── actor.py             # Actor: loads a (Qwen2.5-VL) model with optional LoRA / 4-bit quantization
│   ├── lmm_kits/            # Model-specific patches and data processors for Qwen2.5-VL
│   ├── ring_attn_utils.py   # Ring-attention helpers used by Actor
│   └── utils.py             # Log-prob and position-id helpers
│
├── trl/                     # Bundled, modified copy of Hugging Face TRL (0.18.0.dev0) — see below
├── scripts/train.slurm      # Minimal SLURM job template for GRPO / KTO / PPO training
├── interactive_agents.yml   # Conda environment
└── requirements.txt         # pip requirements
```

### How the pieces fit together

```
SceneImageDataset (dataset root, split)
        │  one image + its scene metadata per item
        ▼
AdaptiveCommunicationDataset
        │  picks a distractor, builds the speaker prompt,
        │  distorts both images for the listener, shuffles A/B
        ▼
collate_fn ──► Custom{GRPO,KTO,PPO}Trainer / CustomEval
                  │  speaker (LoRA) generates a description
                  │  listener answers "image 1" / "image 2"
                  ▼
           reward / accuracy (trainers/utils.py)
```

### The bundled `trl/` package

`trl/` is a modified copy of Hugging Face TRL, and it is the version the code imports. TRL is not listed in `requirements.txt`, and the scripts expect the repository root on `PYTHONPATH`. The changes compared with upstream:

- `trl/trainer/grpo_trainer_sigmoid.py` and `grpo_config_sigmoid.py`: the sigmoid GRPO variant used by `train_grpo_sigmoid.py`.
- Smaller edits in `grpo_trainer.py`, `kto_trainer.py` and `utils.py`.

---

## Setup

### Environment

```bash
conda env create -f interactive_agents.yml   # Python 3.10
conda activate interactive_agents
export PYTHONPATH="$PYTHONPATH:$PWD"         # so the bundled trl/ and local packages are importable
```

`requirements.txt` lists the same core dependencies for a pip-based setup (including `torch==2.5.1`).

### Hardware

All scripts run as a single Python process and spread the models over the visible GPUs:

- **Training:** the listener is placed on `cuda:0`, and the speaker is split across the GPUs (`device_map="balanced_low_0"`).
- **`evaluate.py`:** the listener goes on `cuda:0` and the speaker on `cuda:1`, so at least **two GPUs** are required.

With the default 7B models, previous runs used 3–4 × 80 GB GPUs (A100/H100).

### Logging

The scripts log to Weights & Biases by default (`--report_to wandb`).

- **To use W&B:** run `wandb login`, or export `WANDB_API_KEY`. The code does not read `.env` files automatically; `.env.example` only lists the variables.
- **To turn logging off:** pass `--report_to none`.

### Data

Every script takes a dataset root via `--dataset_root_path`. CLEVR and CUB are both supported, as long as the folder has this layout:

```
<dataset_root>/
├── images/
│   ├── train/   <image files>
│   └── val/     <image files>
└── scenes/
    ├── CLEVR_train_scenes.json
    └── CLEVR_val_scenes.json
```

- **File names:** the scene files keep the `CLEVR_` prefix for every dataset, CUB included.
- **Scene file format:** each file is `{"scenes": [...]}`. Each scene needs:
  - `image_filename`, relative to `images/<split>/`
  - `image_index`, used as the sample id
  - a **non-empty** `objects` list. Samples without objects are skipped.

---

## Training

Run the scripts from the repository root. Pass `--output_dir`, or `--save_path` for PPO, explicitly, because the default paths point to the original cluster.

**GRPO**

```bash
python train_grpo.py \
  --dataset_root_path /path/to/CLEVR_v1.0/ \
  --agent1_model_name Qwen/Qwen2.5-VL-7B-Instruct \
  --num_generations 4 \
  --output_dir checkpoints/grpo
```

**GRPO with sigmoid loss.** This takes the same options as GRPO, plus:
- `--sigmoid_loss_type bounded|unbounded`
- `--sigmoid_temperature`

```bash
python train_grpo_sigmoid.py --dataset_root_path /path/to/data/ --output_dir checkpoints/grpo_sigmoid
```

**KTO**

```bash
python train_kto.py \
  --dataset_root_path /path/to/CUB/ \
  --output_dir checkpoints/kto
```

**PPO**

```bash
python train_ppo.py \
  --dataset_root_path /path/to/CLEVR_v1.0/ \
  --rollout_batch_size 8 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --save_path checkpoints/ppo
```

**On SLURM**, fill in the `<PLACEHOLDER>` values in `scripts/train.slurm`, then run:

```bash
mkdir -p logs
sbatch scripts/train.slurm grpo /path/to/CLEVR_v1.0/   # or: kto, ppo
```

### Common options

| Option | Default | Meaning |
|---|---|---|
| `--agent1_model_name` | `Qwen/Qwen2.5-VL-7B-Instruct` | Speaker model. GRPO and evaluation also handle `FanqingM/MM-Eureka-Qwen-7B` and `maifoundations/Visionary-R1`, which answer inside `<answer>` (and `<info>`) tags. |
| `--agent2_model_name` | `Qwen/Qwen2.5-VL-7B-Instruct` | Listener model (frozen). |
| `--distortion_type` | `central_scotoma` | Listener impairment: `central_scotoma`, `blur`, `grayscale` or `none`. |
| `--difficulty_level` | `1` | Distortion strength. For `central_scotoma`, `0` = radius 1 px and `1` = radius 100 px. |
| `--max_samples_train` / `--max_samples_eval` | `100` / `20` | Number of base images used (GRPO, KTO). |
| `--lora_rank`, `--lora_alpha`, `--target_modules` | `32`, `16`, `q_proj v_proj` | LoRA settings for the speaker. |
| `--gen_temperature` | `1.0` (GRPO), `0.7` (KTO) | Speaker sampling temperature. |
| `--get_logit_reward True` | off | The listener counts as correct only if its probability for the right image is ≥ 0.9. By default the listener's text answer is used. |
| `--stochastic_reward` | off | The listener samples its answer (`--agent2_temperature`) instead of answering greedily. |

> **Note:** `--get_logit_reward` is parsed as a Python `bool`, so any value turns it on (even `False`). Leave it out to use the text reward.

KTO-specific hyperparameters keep a `kto_` prefix, for example `--kto_learning_rate` and `--kto_beta`. Run any script with `--help` to see all of its options.

---

## Evaluation

`evaluate.py` measures **listener accuracy**: the fraction of samples where the listener picks the image the speaker described. It works for checkpoints from any training method. It evaluates every checkpoint in a fixed list of training steps (`checkpoints = [...]` at the top of `main()`). Checkpoint `0` stands for the base model without an adapter.

```bash
python evaluate.py \
  --dataset_root_path /path/to/CLEVR_v1.0/ \
  --adapter_path_base checkpoints/grpo/ \
  --agent1_model_name Qwen/Qwen2.5-VL-7B-Instruct \
  --response_parsing plain \
  --output_dir eval_results/grpo
```

The script expects one folder per step under `--adapter_path_base`, named `checkpoint-<step>`. Edit the `checkpoints` list in `main()` to match the checkpoints you saved.

- **`--response_parsing plain`:** the speaker's raw text is passed to the listener.
- **`--response_parsing answer_tags`:** the description is first extracted from `<answer>` (and `<info>`) tags. Use this for MM-Eureka and Visionary-R1.
- **`--zero_shot 1`:** evaluate only the base speaker model.

**Outputs** (in `--output_dir`):
- `eval_results_<checkpoint>.json`: accuracy and counts for each checkpoint.
- `eval_results_summary.json`: all checkpoints together.
- `checkpoint-<i>/generated_responses.json`: the speaker's descriptions and the listener's results. `<i>` is the checkpoint's position in the list, not its training step.

`evaluate_kto.py` and `evaluate_ppo.py` each evaluate a single checkpoint given with `--adapter_path`.
