# RIGID: Relational Spatial Alignment for Vision-Language-Action Models

[Paper](https://qm-ipalab.github.io/RIGID/static/papers/rigid.pdf) · [Project page](https://qm-ipalab.github.io/RIGID/) · [Training](#train) · [Evaluation](#evaluate)

RIGID transfers spatial relationships from a frozen VGGT teacher to an OpenVLA-OFT policy. During training, the policy learns to match attention within each camera view and across the two views. At inference time the policy uses the agent and wrist RGB images and robot state. It needs no VGGT model.

This release covers **OpenVLA simulation** on LIBERO and LIBERO-Plus. Each suite has its own policy, trained on standard LIBERO demonstrations. The same policy is evaluated on both benchmarks.

| Success rate reported in the paper | Spatial | Object | Goal | Long | Average |
| --- | ---: | ---: | ---: | ---: | ---: |
| LIBERO | 99.6% | 99.8% | 98.4% | 96.1% | 98.5% |
| LIBERO-Plus | 86.6% | 74.3% | 71.1% | 67.8% | 75.0% |

See Tables 1 and 2 for the full comparisons. These are the paper's results. The instructions below produce a new training run.

## Release checklist

- [x] OpenVLA fine-tuning with two-view RIGID
- [x] LIBERO and LIBERO-Plus evaluation
- [ ] Publish fine-tuned RIGID checkpoints for all four suites and add download links

## Setup

Run all commands from the repository root in a Linux shell. The training configuration uses two NVIDIA H100 80 GB GPUs, Python 3.10 and BF16. Use a CUDA-compatible PyTorch installation. The example uses CUDA 12.6.

```bash
git clone --branch release https://github.com/QM-IPAlab/RIGID.git
cd RIGID
conda create -n rigid python=3.10 -y
conda activate rigid
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

The requirements pin the bidirectional OpenVLA-OFT Transformers fork. Use a fresh environment to avoid conflicts with other installations of `transformers`, `prismatic`, `libero` or `vggt`.

### OpenVLA and VGGT code

We use the OpenVLA-OFT backbone, RLDS pipeline, VGGT implementation and rollout helpers from [Spatial Forcing](https://github.com/OpenHelix-Team/Spatial-Forcing/tree/d283b75ab2b92c45a043c8f17cdf57be2d294b2b/openvla-SF). Fetch the source directories at the tested revision.

```bash
mkdir -p third_party
git clone --filter=blob:none --no-checkout https://github.com/OpenHelix-Team/Spatial-Forcing.git third_party/Spatial-Forcing
git -C third_party/Spatial-Forcing sparse-checkout set openvla-SF/prismatic openvla-SF/vggt openvla-SF/experiments/robot
git -C third_party/Spatial-Forcing checkout d283b75ab2b92c45a043c8f17cdf57be2d294b2b
python -m unittest discover -s tests -v
```

To reuse a checkout, set `SF_ROOT` to its `openvla-SF` directory. The unit tests run on CPU without model weights or demonstrations.

### Data and base weights

Download [OpenVLA-7B](https://huggingface.co/openvla/openvla-7b) for training and evaluation. Training also requires [VGGT-1B](https://huggingface.co/facebook/VGGT-1B) and the [modified LIBERO RLDS demonstrations](https://huggingface.co/datasets/openvla/modified_libero_rlds). The commands use the Hugging Face CLI installed with the requirements.

```bash
hf download openvla/openvla-7b --local-dir ckpts/openvla-7b
hf download facebook/VGGT-1B model.pt --local-dir ckpts
hf download openvla/modified_libero_rlds --repo-type dataset --local-dir data/libero
```

For a single suite, add `--include 'libero_spatial_no_noops/*'` to the dataset command and replace the suite name as needed.

```text
RIGID/
├── rigid/                    # Training, alignment and evaluation
├── third_party/
│   ├── Spatial-Forcing/openvla-SF/
│   ├── LIBERO/               # Evaluation only
│   └── LIBERO-plus/          # Evaluation only
├── ckpts/
│   ├── openvla-7b/           # config.json, tokenizer and model shards
│   └── model.pt              # VGGT
├── data/libero/
│   ├── libero_spatial_no_noops/1.0.0/
│   ├── libero_object_no_noops/1.0.0/
│   ├── libero_goal_no_noops/1.0.0/
│   └── libero_10_no_noops/1.0.0/
└── outputs/                  # Created locally
```

## Train

```bash
torchrun --standalone --nproc-per-node=2 -m rigid.train --suite libero_spatial
```

Repeat with `libero_object`, `libero_goal` and `libero_10` (Long). Each run saves an evaluation checkpoint every 10,000 steps and at the final step. Use a new `--output` directory for a repeat run. To test the training path on one GPU first, run

```bash
torchrun --standalone --nproc-per-node=1 -m rigid.train \
  --suite libero_spatial --batch-size 1 --shuffle-buffer 256 --steps 2 --output outputs/smoke
```

| Parameter | Default |
| --- | --- |
| Batch | 8 per GPU, 16 total on two GPUs |
| Updates | 30,000 per suite, following Table S1 |
| Optimization | AdamW, 1,000 steps of linear warmup, 5e-4 peak, 5e-5 after 20,000 steps |
| Policy | LoRA rank 32, L1 action regression, 8 actions per chunk |
| Alignment | OpenVLA hidden state 24, VGGT global block index 12, weight 0.5 |
| Transport | Normalized Euclidean patch distance, Sinkhorn regularization 0.05, 50 iterations |
| EMA | Decay 0.999, updates from step 1,000 |
| Seed | 3407 plus process rank |

[Alignment](rigid/alignment.py) averages the teacher's post-softmax attention over heads and removes special tokens. The two-view implementation adds the agent-to-wrist loss to the mean of the two within-view losses. [Training](rigid/train.py) combines this with action loss. Checkpoints contain the LoRA adapter, action head, proprioception projector and normalization statistics. The teacher and training-only projections are omitted.

## Evaluate

### Benchmarks

Both repositories provide the same Python package. Keep them as separate checkouts. The evaluator selects one per process and writes a separate `LIBERO_CONFIG_PATH` under `outputs/config/`. It leaves the user's home configuration untouched.

For [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) run

```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git third_party/LIBERO
git -C third_party/LIBERO checkout 8f1084e3132a39270c3a13ebe37270a43ece2a01
export MUJOCO_GL=egl
python -m rigid.evaluate --check
```

For [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus), install the [system dependencies](https://github.com/sylvestf/LIBERO-plus#installation) including ImageMagick's MagickWand library. Download and extract the [additional assets](https://huggingface.co/datasets/Sylvest/LIBERO-plus) so that `third_party/LIBERO-plus/libero/libero/assets/` contains the asset directories.

```bash
git clone https://github.com/sylvestf/LIBERO-plus.git third_party/LIBERO-plus
git -C third_party/LIBERO-plus checkout 4976dc30028e805ff8094b55501d532c48fec182
hf download Sylvest/LIBERO-plus assets.zip --repo-type dataset --local-dir data/plus
unzip data/plus/assets.zip -d third_party/LIBERO-plus/libero/libero
export MUJOCO_GL=egl
python -m rigid.evaluate --plus --check
```

The checks load task definitions and the first initial states without a trained policy. Expect 10 Spatial tasks on LIBERO and 2,402 on LIBERO-Plus. Use `--benchmark-root` to point to an existing checkout. For headless rollouts, the host needs an EGL-capable graphics driver.

### Rollouts

Until the fine-tuned weights are released, use a checkpoint from [training](#train). Match the suite to the checkpoint. For a quick rollout add `--limit 1 --trials 1`.

```bash
suite=libero_spatial
checkpoint="outputs/${suite}--30000_chkpt"
python -m rigid.evaluate --suite "$suite" --checkpoint "$checkpoint"
python -m rigid.evaluate --suite "$suite" --checkpoint "$checkpoint" --plus
```

Standard evaluation uses 50 trials per task. LIBERO-Plus uses one trial per variant and prints success counts for each perturbation category. The default evaluation seed is 7. To aggregate a category across suites, divide its total successes by its total trials.

## Acknowledgments

RIGID builds on [OpenVLA](https://github.com/openvla/openvla), [OpenVLA-OFT](https://github.com/moojink/openvla-oft), [Spatial Forcing](https://github.com/OpenHelix-Team/Spatial-Forcing), [VGGT](https://github.com/facebookresearch/vggt), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus). See [LICENSE](LICENSE) and the [Spatial Forcing notice](LICENSE-Spatial-Forcing). External code, data and weights are distributed by their respective authors under their own terms.
