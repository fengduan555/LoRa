import os
import torch
from PIL import Image, ImageDraw
from diffusers import StableDiffusionPipeline, EulerAncestralDiscreteScheduler

BASE_MODEL = "models/Counterfeit-V2.5_fp16.safetensors"
LORA_PATH = "outputs/px_style_lora/px_style.safetensors"
OUT_DIR = "result/eval_pixel_post"
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 42
STEPS = 25
CFG = 7.0
LORA_WEIGHT = 0.9
PIXEL_RES = 128  # 128px 像素网格（想更复古可试 96 或 64）

NEG_PROMPT = (
    "lowres, bad anatomy, bad hands, blurry, worst quality, low quality, "
    "3d, realistic, photo, watermark, text, checkered background, grid background"
)

PROMPTS = [
    ("P1_basic",  "px_style, pixel art, hatsune miku, solo, upper body, outdoors, blue sky"),
    ("P2_outfit", "px_style, pixel art, hatsune miku, solo, aqua hair, twintails, wearing red hoodie, headphones, holding coffee cup, cafe"),
    ("P3_scene",  "px_style, pixel art, hatsune miku, solo, full body, running, night city street, neon lights"),
    ("P4_other",  "px_style, pixel art, solo, pink hair, casual sweater, park, sunny day"),
]


def pixelize(img: Image.Image, target_res: int = 128, n_colors: int | None = None):
    small = img.resize((target_res, target_res), Image.Resampling.NEAREST)
    if n_colors is not None:
        small = small.quantize(
            colors=n_colors,
            method=Image.Quantize.MEDIANCUT,
            dither=Image.Dither.NONE,
        ).convert("RGB")
    display = small.resize((512, 512), Image.Resampling.NEAREST)
    return small, display


def make_grid(rows_imgs, row_labels, col_labels, cell=512, header=36, left=110):
    n_rows, n_cols = len(rows_imgs), len(rows_imgs[0])
    canvas = Image.new("RGB", (left + n_cols * cell, header + n_rows * cell), (22, 22, 22))
    draw = ImageDraw.Draw(canvas)
    for c, label in enumerate(col_labels):
        draw.text((left + c * cell + 10, 10), label, fill=(245, 245, 245))
    for r, row in enumerate(rows_imgs):
        draw.text((10, header + r * cell + 20), row_labels[r], fill=(245, 245, 245))
        for c, img in enumerate(row):
            canvas.paste(img, (left + c * cell, header + r * cell))
    return canvas


def main():
    pipe = StableDiffusionPipeline.from_single_file(
        BASE_MODEL, torch_dtype=torch.float16
    ).to("cuda")
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.enable_attention_slicing()

    pipe.load_lora_weights(LORA_PATH, adapter_name="px")
    pipe.set_adapters(["px"], adapter_weights=[LORA_WEIGHT])

    col_labels = [
        f"raw 512 (w={LORA_WEIGHT})",
        f"{PIXEL_RES}px NEAREST",
        f"{PIXEL_RES}px + 48 colors",
        f"{PIXEL_RES}px + 32 colors",
    ]
    grid_rows = []

    for tag, prompt in PROMPTS:
        print(f"Generating {tag}...")
        gen = torch.Generator("cuda").manual_seed(SEED)
        raw = pipe(
            prompt=prompt,
            negative_prompt=NEG_PROMPT,
            num_inference_steps=STEPS,
            guidance_scale=CFG,
            width=512,
            height=512,
            clip_skip=2,
            generator=gen,
        ).images[0]

        _, disp_nearest = pixelize(raw, PIXEL_RES, None)
        small_48, disp_48 = pixelize(raw, PIXEL_RES, 48)
        small_32, disp_32 = pixelize(raw, PIXEL_RES, 32)

        # 同时保存 128px 原生像素图，方便直接当素材用
        small_48.save(os.path.join(OUT_DIR, f"{tag}_128px_48c.png"))
        small_32.save(os.path.join(OUT_DIR, f"{tag}_128px_32c.png"))

        grid_rows.append([raw, disp_nearest, disp_48, disp_32])

    grid = make_grid(grid_rows, [p[0] for p in PROMPTS], col_labels)
    out_path = os.path.join(OUT_DIR, "post_compare.png")
    grid.save(out_path)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()