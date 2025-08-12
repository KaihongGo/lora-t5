# LoRA finetuning for T5 on custom instruction data

This project shows how to finetune `t5-small` using PEFT-LoRA on instruction-style datasets.

Typical data format (JSONL): one object per line with keys:
- instruction (string)
- input (string, optional)
- output (string)

## Development Setup

### Prerequisites

This project requires Python 3.10. Use conda to create the environment and manage dependencies.

#### Creating a Conda Environment

1. Create a conda environment with Python 3.10:
```bash
conda create -n lora-t5 python=3.10
```

2. Activate the environment:
```bash
conda activate lora-t5
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. To deactivate the environment when done:
```bash
conda deactivate
```

Quick start (HF dataset):

```bash
python finetune_t5_lora.py \
  --hf_dataset samsum \
  --output_dir outputs/t5-small-lora-samsum \
  --gradient_checkpointing \
  --bf16
```

Quick start (local files):

```bash
python finetune_t5_lora.py \
  --train_file data/train.jsonl \
  --validation_file data/validation.jsonl \
  --output_dir outputs/t5-small-lora-instruct
```

Demo data

- Small sample datasets are included under `data/`:
  - `data/train.jsonl`
  - `data/validation.jsonl`

Each line is a JSON object with keys: `instruction`, `input` (optional), `output`.
You can train on the demo right away:

```bash
python finetune_t5_lora.py \
  --model_name t5-small \
  --dataset_dir data \
  --output_dir outputs/t5-small-lora-demo \
  --gradient_checkpointing \
  --bf16
```
# lora-t5
