import sys
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "models" / "Counterfeit-V2.5_fp16.safetensors"
LORA = ROOT / "outputs" / "miku_lora" / "miku_px.safetensors"
OUT = ROOT / "outputs" / "miku_lora" / "samples"

PROMPTS = [
    "miku_px, long_hair, smile, looking_at_viewer, standing, full_body",
    "miku_px, twintails, blue_eyes, dress, open_mouth",
    "miku_px, holding, sitting, simple_background",
    "miku_px, short_hair, smile, close-up",
]

NEG = "lowres, bad anatomy, worst quality, low quality"


def main():
    lora = Path(sys.argv[1]) if len(sys.argv) > 1 else LORA
    OUT.mkdir(parents=True, exist_ok=True)
    pipe = StableDiffusionPipeline.from_single_file(
        str(BASE), torch_dtype=torch.float16, safety_checker=None
    ).to("cuda")
    pipe.load_lora_weights(str(lora))
    print("lora loaded:", lora)

    for i, p in enumerate(PROMPTS):
        for s in range(2):
            g = torch.Generator("cuda").manual_seed(s)
            img = pipe(
                p, negative_prompt=NEG, num_inference_steps=30,
                guidance_scale=7.0, clip_skip=2, generator=g,
                width=512, height=512,
            ).images[0]
            path = OUT / f"test_{i}_s{s}.png"
            img.save(path)
            print("saved", path)


if __name__ == "__main__":
    main()
