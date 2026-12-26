# Diffusion Personalization

How much training does it take for Stable Diffusion to recognize one terrier in a new scene? I trained a DreamBooth LoRA adapter and compared outputs from the same snowy-mountain prompt across checkpoints. At 1,350 steps, the model reproduced the terrier’s eye patches and wiry muzzle. By 1,900 steps, red objects had appeared on the dog and in the snow.

![Three generated validation samples of a dog against snowy mountains, ordered by training step.](figures/checkpoints.jpg)

*Steps 150, 1,350 and 1,900, left to right. Each panel uses the same validation sample index.*

[Read the experiment](docs/study.md) · [Run the base-model and adapter editing comparison](scripts/compare_edits.py)

Roee Tekoah · Image Processing coursework, Hebrew University of Jerusalem · Grade 100/100

## Repeating the experiments

I kept the dog prompt fixed and varied the training photos. Use a new output directory for each set. The training launcher runs locally and saves four validation images at every 50th optimization step. Add --dry-run to inspect the command.

    python scripts/train.py --model models/sd15 --photos photos/curated --out runs/curated
    python scripts/train.py --model models/sd15 --photos photos/repetitive --out runs/repetitive

The [strength sweep](scripts/compare_edits.py) changes how much noise is added to the input before denoising. The [method comparison](scripts/compare_methods.py) fixes strength and pairs each reference with a base edit, an independent text-only generation and a personalized edit. The two edits reuse the same noise seed. The text-only column uses a new seed per row and never receives the input photo.

    python scripts/compare_edits.py --model models/sd15 --adapter runs/curated/checkpoint-1350/pytorch_lora_weights.safetensors --image example.jpg --out strengths
    python scripts/compare_methods.py --model models/sd15 --adapter runs/curated/checkpoint-1550/pytorch_lora_weights.safetensors --images example.jpg second.jpg --out comparison.png

The saved method-comparison script points to step 1,550. The separately documented editing study used step 1,350. The public edition takes explicit inputs and shares model components to reduce memory use. Supply your own local Stable Diffusion 1.5 directory and photos. No training inputs, model weights or generated run folders are included.

### Environment and attribution

Use a CUDA environment with PyTorch 2.8, torchvision 0.23, Diffusers 0.37 (the original environment used 0.37.0.dev0), Transformers 4.57, Accelerate 1.10, PEFT 0.17, Pillow 11, NumPy 2 and tqdm. The [training script](scripts/train_dreambooth_lora.py) is adapted from the Hugging Face Diffusers DreamBooth example under [Apache 2.0](scripts/LICENSE-Diffusers). My changes save local validation images by optimization step. This edition drops a duplicate epoch trigger and fixes cleanup. The comparison scripts and experiment setup are separate from the upstream trainer.
