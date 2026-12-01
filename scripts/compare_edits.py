"""Compare SDEdit outputs with and without a personalization adapter."""

import argparse
from pathlib import Path

NEGATIVE_PROMPT = (
    "blurry, low quality, deformed, bad anatomy, extra limbs, extra legs, "
    "weird eyes, text, watermark"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="Local Diffusers model directory")
    parser.add_argument("--adapter", required=True, type=Path, help="Adapter .safetensors file")
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--prompt", default="An image of TOK dog wearing a wizard hat")
    parser.add_argument("--strengths", nargs="+", type=float, default=[0.3, 0.5, 0.7])
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.steps < 1 or any(not 0 < s <= 1 or int(s * args.steps) < 1 for s in args.strengths):
        parser.error("Each strength must be in (0, 1] and yield at least one denoising step.")
    if not args.model.is_dir() or not (args.model / "model_index.json").is_file():
        parser.error("--model must identify a local Diffusers-format model directory.")
    if not args.image.is_file() or not args.adapter.is_file() or args.adapter.suffix != ".safetensors":
        parser.error("Provide an existing input image and a .safetensors adapter file.")

    import torch
    from PIL import Image
    from diffusers import StableDiffusionImg2ImgPipeline

    if not torch.cuda.is_available():
        parser.error("This comparison requires CUDA.")
    with Image.open(args.image) as source:
        image = source.convert("RGB").resize((512, 512), Image.Resampling.BICUBIC)
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        str(args.model), torch_dtype=torch.float16, local_files_only=True
    ).to("cuda")
    args.out.mkdir(parents=True, exist_ok=True)
    for mode in ("base", "lora"):
        if mode == "lora":
            pipe.load_lora_weights(str(args.adapter.parent), weight_name=args.adapter.name)
        for strength in args.strengths:
            result = pipe(
                prompt=args.prompt,
                negative_prompt=NEGATIVE_PROMPT,
                image=image,
                strength=strength,
                num_inference_steps=args.steps,
                guidance_scale=7.5,
                generator=torch.Generator("cuda").manual_seed(args.seed),
            ).images[0]
            result.save(args.out / f"{mode}-strength-{strength:g}.png")


if __name__ == "__main__":
    main()
