# Fine-Tune a Vision-Language Model on Satellite Imagery

Fine-tune [LiquidAI/LFM2.5-VL-450M](https://huggingface.co/LiquidAI/LFM2.5-VL-450M) on satellite imagery tasks using

- [liquid-finetune](https://github.com/Liquid4All/liquid-finetune/): Liquid AI's fine-tuning framework for LFM models.
- [Modal](https://modal.com): serverless GPU cloud for running data prep and training without managing infrastructure.
- [VRSBench](https://huggingface.co/datasets/xiang709/VRSBench) dataset (NeurIPS 2024) which supports three tasks:
    - **VQA**: answer questions about satellite images (123K QA pairs)
    - **Visual Grounding**: detect and localize objects with bounding boxes (52K references)
    - **Captioning**: generate detailed descriptions of satellite scenes (29K captions)

<img src="./assets/demo.png" width="800" alt="Satellite imagery tasks: grounding, VQA, and captioning on an airport scene" />

## Quickstart

1. **Install and authenticate** (run from `cookbook/examples/satellite-vlm/`): [Modal](https://modal.com) provides serverless GPUs you pay for per second. New accounts include $30 of free credit, enough to run this example end to end. No local GPU required.

    ```bash
    uv sync
    uv run python -m modal setup
    uv run huggingface-cli login
    ```

2. **Prepare data** (~12 GB): the download and conversion run inside a Modal container, and the resulting data is pushed to a Modal volume where the fine-tuning job will pick it up.

    ```bash
    uv run python prepare_vrsbench.py --task all --modal
    ```

3. **Clone liquid-finetune and kick off fine-tuning** on an H100, checkpoints saved to the `satellite-vlm` Modal volume:

    ```bash
    git clone https://github.com/Liquid4All/liquid-finetune/
    cd liquid-finetune
    uv sync
    uv run liquid-finetune ../configs/vrsbench_multitask_modal.yaml
    ```


## How It Works

All heavy computation runs in the cloud. The only things that run locally are the `prepare_vrsbench.py` launcher and the `liquid-finetune` CLI, both of which just submit jobs and stream logs.

1. **Data prep (Modal CPU container):** `prepare_vrsbench.py --modal` spins up a Modal container, downloads VRSBench (~12 GB) from Hugging Face, converts it to JSONL, and writes everything to a Modal volume named `satellite-vlm`.
2. **Training (Modal H100):** `liquid-finetune` submits a training job that reads data from the same volume, fine-tunes the model, and saves checkpoints back to the volume.
3. **Retrieval (local):** you pull the checkpoints from the volume to your local machine with `modal volume get`.

```mermaid
sequenceDiagram
    participant Local as Local Computer
    participant DataPrep as Modal: Data Prep (CPU)
    participant HF as Hugging Face Hub
    participant Vol as Modal Volume: satellite-vlm
    participant Train as Modal: Training (H100)

    Local->>DataPrep: python prepare_vrsbench.py --modal
    DataPrep->>HF: download VRSBench (~12 GB)
    HF-->>DataPrep: raw images + annotations
    DataPrep->>Vol: write images + JSONL files

    Local->>Train: uv run liquid-finetune vrsbench_multitask_modal.yaml
    Train->>Vol: read training data
    Vol-->>Train: images + JSONL
    Train->>Vol: save model checkpoints

    Local->>Vol: modal volume get satellite-vlm
    Vol-->>Local: model checkpoints
```

## Data Preparation

`prepare_vrsbench.py` downloads VRSBench from Hugging Face and converts it to the JSONL format required by liquid-finetune.

**Modal (recommended):** runs entirely in the cloud, writes directly to the `satellite-vlm` Modal volume:

    uv run python prepare_vrsbench.py --task all --modal

**Local (for development):** single task or limited sample count for quick iteration:

    uv run python prepare_vrsbench.py --task vqa --limit 500

Output files (written to `./data/` locally, or to the Modal volume with `--modal`):
- `vrsbench_{task}_train.jsonl`: training data
- `vrsbench_{task}_eval.jsonl`: evaluation data


## Training

Run from the `liquid-finetune` root (cloned in the Quickstart):

    uv run liquid-finetune ../configs/vrsbench_multitask_modal.yaml

The job runs on an H100, streams logs to your terminal, and saves checkpoints to the `satellite-vlm` Modal volume under `/satellite-vlm/outputs/`.

To enable experiment tracking, uncomment `tracker: "wandb"` in the config.


## Retrieving Checkpoints

List and download checkpoints from the Modal volume:

    modal volume ls satellite-vlm outputs/
    modal volume get satellite-vlm /satellite-vlm/outputs/<run-name> ./outputs


## Data Format

The grounding task uses JSON bounding box format with 0-1 normalized coordinates, matching the LFM VLM's pretraining format:

    User:      Inspect the image and detect the large white ship.
               Provide result as a valid JSON:
               [{"label": str, "bbox": [x1,y1,x2,y2]}, ...].
               Coordinates must be normalized to 0-1.

    Assistant: [{"label": "ship", "bbox": [0.37, 0.00, 0.80, 0.99]}]

VQA and captioning use standard question-answer format with no special structure.


## Evaluation

Benchmarks run automatically during training at every `eval_steps`:

- **VQA**: `short_answer` metric (case-insensitive substring match)
- **Grounding**: `grounding_iou` metric (IoU@0.5 threshold)
- **Captioning**: `CIDEr` or `BLEU` metrics

Each eval dataset can be limited (e.g., 500 samples) via the `limit` field in the YAML config for faster iteration.

**Running a full standalone evaluation:** to evaluate on the complete dataset without retraining, use `configs/vrsbench_full_eval.yaml`. Set `eval_on_start: true`, remove the `limit` fields, and point the config at your checkpoint path. The model runs the full evaluation at step 0, logs results to WandB, and terminates.


## AI in Space Hackathon

This example is the official starting point for the [**AI in Space Hackathon**](https://luma.com/n9cw58h0), a fully online event organised in partnership between [DPhi Space](https://github.com/DPhi-Space/SimSat) and Liquid AI, open to builders from all around the globe.

Use this fine-tuning pipeline as your baseline and push it further with real satellite data.

<div align="center">
<img src="./assets/hackathon_banner.jpeg" style="width: 70%; max-width: 70%; height: auto;" alt="AI in Space Hackathon" />
</div>

<div align="center">
<a href="https://luma.com/n9cw58h0"><img src="https://img.shields.io/badge/Register%20for%20the%20Event-C026D3?style=for-the-badge" alt="Register for the Event" /></a>
</div>
