# Diffusion Personalization

How much training does it take for Stable Diffusion to recognize one terrier in a new scene? I trained a DreamBooth LoRA adapter and compared outputs from the same snowy-mountain prompt across checkpoints. At 1,350 steps, the model reproduced the terrier’s eye patches and wiry muzzle. By 1,900 steps, red objects had appeared on the dog and in the snow.

![Three generated validation samples of a dog against snowy mountains, ordered by training step.](figures/checkpoints.jpg)

*Steps 150, 1,350 and 1,900, left to right. Each panel uses the same validation sample index.*

[Read the experiment](docs/study.md) · [Run the base-model and adapter editing comparison](scripts/compare_edits.py)

Roee Tekoah · Image Processing coursework, Hebrew University of Jerusalem · Grade 100/100
