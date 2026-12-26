"""Compare SDEdit, text generation with LoRA, and SDEdit with LoRA."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def sheet(rows, path, size=384):
    canvas = Image.new("RGB", (size*4, 40+len(rows)*size), "#10272a")
    draw = ImageDraw.Draw(canvas)
    for j, label in enumerate(("Input", "SDEdit", "LoRA from text", "LoRA + SDEdit")):
        draw.text((size*(j+.5), 20), label, anchor="mm", font=ImageFont.load_default(size=16))
    for i, row in enumerate(rows):
        for j, tile in enumerate(row):
            canvas.paste(tile.resize((size, size), Image.Resampling.LANCZOS), (j*size, 40+i*size))
    canvas.save(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "adapter", "out"):
        p.add_argument("--"+flag, type=Path, required=True)
    p.add_argument("--images", nargs="+", type=Path, required=True)
    p.add_argument("--prompt", default="TOK dog on a beach at sunset, realistic photo")
    p.add_argument("--strength", type=float, default=.65)
    args = p.parse_args()
    if not .02 <= args.strength <= 1:
        p.error("Choose a strength in [0.02, 1].")
    if not (args.model / "model_index.json").is_file() or not args.adapter.is_file() or args.adapter.suffix != ".safetensors":
        p.error("Supply a local Diffusers model and a .safetensors adapter.")
    import torch
    from diffusers import StableDiffusionPipeline, StableDiffusionImg2ImgPipeline
    if not torch.cuda.is_available():
        p.error("Requires a CUDA device.")
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        str(args.model), torch_dtype=torch.float16, local_files_only=True
    ).to("cuda")
    pipe.enable_attention_slicing()
    negative = "blurry, low quality, deformed, bad anatomy, extra limbs, weird eyes, text, watermark"
    common = dict(prompt=args.prompt, negative_prompt=negative, num_inference_steps=50, guidance_scale=7.5)

    def edit(image):
        return pipe(image=image, strength=args.strength, **common,
                    generator=torch.Generator("cuda").manual_seed(42)).images[0]

    rows = []
    for filename in args.images:
        with Image.open(filename) as original:
            image = original.convert("RGB").resize((512, 512))
        rows.append([image, edit(image)])

    # Share components instead of holding three copies on the GPU.
    pipe.load_lora_weights(str(args.adapter.parent), weight_name=args.adapter.name)
    generator = StableDiffusionPipeline(**pipe.components)
    for i, row in enumerate(rows):
        row.append(generator(**common, generator=torch.Generator("cuda").manual_seed(42+i)).images[0])
        row.append(edit(row[0]))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    sheet(rows, args.out)


if __name__ == "__main__":
    main()
