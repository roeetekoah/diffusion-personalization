"""Recreate one dog personalization run from a local model and photos."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def command(args):
    return [sys.executable, "-m", "accelerate.commands.launch",
            "--num_processes=1", "--num_machines=1", "--num_cpu_threads_per_process=1",
            str(Path(__file__).with_name("train_dreambooth_lora.py")),
            f"--pretrained_model_name_or_path={args.model}",
            f"--instance_data_dir={args.photos}", f"--output_dir={args.out}",
            "--instance_prompt=a photo of TOK dog", "--resolution=512",
            "--train_batch_size=1", "--gradient_accumulation_steps=1",
            "--checkpointing_steps=50", "--learning_rate=1e-4",
            "--lr_scheduler=constant", "--lr_warmup_steps=0", "--max_train_steps=2000",
            "--validation_prompt=A photo of TOK dog on a snowy mountain",
            "--seed=0", "--num_validation_images=4", "--report_to=none"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "photos", "out"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.dry_run:
        print(subprocess.list2cmdline(command(args)))
        return
    if not (args.model / "model_index.json").is_file() or not args.photos.is_dir():
        p.error("Provide a local Diffusers model directory and a folder of training photos.")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        p.error("Choose a new or empty output directory for each training run.")
    subprocess.run(command(args), check=True, env=dict(os.environ, HF_HUB_OFFLINE="1"))


if __name__ == "__main__":
    main()
