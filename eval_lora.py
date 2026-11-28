import glob
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from diffusers import StableDiffusionPipeline

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "models" / "Counterfeit-V2.5_fp16.safetensors"
LORA_DIR = ROOT / "outputs" / "miku_lora"
FINAL = LORA_DIR / "miku_px.safetensors"
OUT = ROOT / "result" / "eval_lora"

SEED = 123
CFG = 7.0
STEPS = 30
NEG = "lowres, bad anatomy, worst quality, low quality"
WEIGHTS = [0.0, 0.5, 0.7, 0.9, 1.1]

PROMPTS = [
    ("P1_basic", "miku_px, 1girl, solo, upper body, pixel art, simple background"),
    ("P2_outfit", "miku_px, 1girl, wearing red hoodie, headphones, holding coffee cup, pixel art"),
    ("P3_scene", "miku_px, 1girl, full body, running, night city street, neon lights, pixel art"),
    ("P4_notrigger", "1girl, solo, pink hair, school uniform, pixel art"),
]

cur_lora = None


def ensure_lora(pipe, path):
    global cur_lora
    if cur_lora == path:
        return
    if cur_lora is not None:
        try:
            pipe.unload_lora_weights()
        except Exception:
            pass
    pipe.load_lora_weights(str(path))
    cur_lora = path


def set_weight(pipe, w):
    adapters = pipe.get_active_adapters()
    if adapters:
        pipe.set_adapters(adapters, adapter_weights=[float(w)] * len(adapters))


@torch.no_grad()
def gen(pipe, prompt, w):
    set_weight(pipe, w)
    g = torch.Generator("cuda").manual_seed(SEED)
    return pipe(
        prompt, negative_prompt=NEG, num_inference_steps=STEPS,
        guidance_scale=CFG, clip_skip=2, generator=g, width=512, height=512,
    ).images[0]


def compose(grid, row_labels, col_labels, path, cell=352):
    nrows, ncols = len(grid), len(grid[0])
    pad, top, left = 6, 24, 130
    W = left + ncols * (cell + pad)
    H = top + nrows * (cell + pad)
    canvas = Image.new("RGB", (W, H), (18, 18, 18))
    d = ImageDraw.Draw(canvas)
    for c, cl in enumerate(col_labels):
        d.text((left + c * (cell + pad), 6), cl, fill=(235, 235, 235))
    for r, rl in enumerate(row_labels):
        d.text((4, top + r * (cell + pad) + cell // 2), rl, fill=(235, 235, 235))
        for c in range(ncols):
            img = grid[r][c].resize((cell, cell), Image.LANCZOS)
            x = left + c * (cell + pad)
            y = top + r * (cell + pad)
            canvas.paste(img, (x, y))
            d.text((x + 4, y + 4), col_labels[c], fill=(255, 255, 0))
    canvas.save(path)
    print("saved", path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pipe = StableDiffusionPipeline.from_single_file(
        str(BASE), torch_dtype=torch.float16, safety_checker=None
    ).to("cuda")

    ensure_lora(pipe, FINAL)
    grid, rows = [], []
    for name, prompt in PROMPTS:
        row = []
        for w in WEIGHTS:
            row.append(gen(pipe, prompt, w))
            print(f"{name} w={w} ({time.time()-t0:.0f}s)")
        grid.append(row)
        rows.append(name)
    compose(grid, rows, [f"w={w}" for w in WEIGHTS], OUT / "prompt_x_weight.png")

    epochs = [("base", FINAL, 0.0)]
    for p in sorted(LORA_DIR.glob("miku_px-*.safetensors")):
        epochs.append((p.stem.replace("miku_px-", "e"), p, 0.8))
    epochs.append(("final", FINAL, 0.8))

    e_grid, e_cols = [], []
    for label, path, w in epochs:
        ensure_lora(pipe, path)
        col = [gen(pipe, PROMPTS[1][1], w), gen(pipe, PROMPTS[2][1], w)]
        e_grid.append(col)
        e_cols.append(f"{label} w{w}")
        print(f"epoch {label} ({time.time()-t0:.0f}s)")

    e_grid_t = list(zip(*e_grid))
    compose(
        [list(r) for r in e_grid_t],
        [PROMPTS[1][0], PROMPTS[2][0]],
        e_cols,
        OUT / "epoch_x_prompt.png",
        cell=320,
    )
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
