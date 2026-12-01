# Personalizing Stable Diffusion for one subject

The experiment asks when a low-rank adapter learns the appearance of a particular dog, how the choice of training photos affects that point, and how much of the subject survives a prompted edit.

## Following one prompt through training

I trained the adapter with the instance prompt `a photo of TOK dog` and generated four validation samples every 50 steps using `A photo of TOK dog on a snowy mountain`. The figure shows the third output from each of three checkpoints of the curated-photo run.

![Generated images at training steps 150, 1,350 and 1,900.](../figures/checkpoints.jpg)

| Training step | What changed |
| --- | --- |
| 150 | The snowy scene was plausible. The dog had a smooth muzzle and lacked the subject’s characteristic wiry facial hair. |
| 1,350 | The wiry muzzle, pale forehead stripe and dark eye patches were recognizable together. I used this checkpoint for the editing comparison. |
| 1,900 | Red objects appeared on the muzzle and in the snow. Late samples also repeated details from the training setting, suggesting overfitting. |

## Training-photo selection

I compared two runs at step 1,350 using the same model, prompts, learning rate and validation settings. One run used the original selection, which varied in focus, lighting, framing and subject size. For the other I manually retained clear, centered photos at a more consistent scale. The curated run reproduced the terrier’s markings more consistently in the saved validation images. Filtering changed several properties together, so the experiment cannot isolate the contribution of sharp focus alone.

| Setting | Recorded value |
| --- | --- |
| Base model and method | Stable Diffusion 1.5, DreamBooth-style LoRA |
| Adapter | Rank 4, U-Net attention, frozen text encoder |
| Training resolution | 512 × 512 |
| Batch size and gradient accumulation | 1 image, 1 accumulation step |
| Learning rate and schedule | 0.0001, constant |
| Training length and seed | 2,000 steps, seed 0 |

## Editing with SDEdit

I passed the same dog photograph to the base model and the model with the step-1,350 adapter. The prompt asked for a wizard hat. I reset the generator to seed 42 before each image and tested strengths of 0.3, 0.5 and 0.7 with 50 inference steps. At 0.5, the personalized edit produced a recognizable hat while retaining the terrier’s face. The base edit distorted the face. The comparison was qualitative and covered one subject.

### Run the editing comparison

The [comparison script](../scripts/compare_edits.py) adapts my original SDEdit driver to accept the input paths and prompt on the command line. Supply a local Diffusers-format Stable Diffusion 1.5 model directory, a compatible LoRA adapter in safetensors format, an image you can use, and an available CUDA device. The training photos and weights are kept outside this repository.

The original environment used PyTorch 2.8.0 with CUDA 12.8, Diffusers 0.37.0.dev0, Transformers 4.57.6, Accelerate 1.10.1, PEFT 0.17.1 and Pillow 11.3.0.

```sh
python scripts/compare_edits.py --model ./sd15 --adapter ./adapter/pytorch_lora_weights.safetensors --image ./subject.jpg --out ./edits --prompt "An image of TOK dog wearing a wizard hat"
```

Each strength produces two files, one from the base model and one from the model with the adapter. The strength controls how much noise is added to the input before denoising.

## Methods used

The base model, DreamBooth training example and image-to-image pipeline were existing tools. My work was the photo selection, checkpoint study, saved validation comparisons and paired editing experiment. [Diffusers DreamBooth example](https://github.com/huggingface/diffusers/tree/main/examples/dreambooth) · [DreamBooth paper](https://arxiv.org/abs/2208.12242) · [SDEdit paper](https://arxiv.org/abs/2108.01073)
