import os
import re
import glob
import torch
from PIL import Image, ImageDraw
from diffusers import StableDiffusionPipeline, EulerAncestralDiscreteScheduler

BASE_MODEL = "models/Counterfeit-V2.5_fp16.safetensors"
LORA_DIR = "outputs/px_style_lora"
OUT_DIR = "result/eval_px_style"
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 42
STEPS = 25
CFG = 7.0
EPOCH_GRID_WEIGHT = 0.8
WEIGHTS = [0.0, 0.5, 0.7, 0.9, 1.1]

NEG_PROMPT = (
    "lowres, bad anatomy, bad hands, blurry, worst quality, low quality, "
    "3d, realistic, photo, watermark, text, checkered background, grid background"
)

PROMPTS = [
    ("P1_basic",     "px_style, hatsune miku, solo, upper body, outdoors, blue sky"),
    ("P2_outfit",    "px_style, hatsune miku, solo, aqua hair, twintails, wearing red hoodie, headphones, holding coffee cup, cafe"),
    ("P3_scene",     "px_style, hatsune miku, solo, full body, running, night city street, neon lights"),
    ("P4_notrigger", "solo, pink hair, casual sweater, park, sunny day"),
]


def sort_lora_key(path: str):
    name = os.path.basename(path)
    m = re.search(r"-(\d+)\.safetensors$", name)
    return (0, int(m.group(1))) if m else (1, 999999)


def short_label(path: str) -> str:
    name = os.path.basename(path)
    m = re.search(r"-(\d+)\.safetensors$", name)
    return f"e{int(m.group(1)):02d}" if m else "final"


def gen_img(pipe, prompt: str) -> Image.Image:
    gen = torch.Generator("cuda").manual_seed(SEED)
    return pipe(
        prompt=prompt,
        negative_prompt=NEG_PROMPT,
        num_inference_steps=STEPS,
        guidance_scale=CFG,
        width=512,
        height=512,
        clip_skip=2,
        generator=gen,
    ).images[0]


def make_grid(rows_imgs, row_labels, col_labels, cell=512, header=36, left=120):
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
    lora_files = sorted(glob.glob(os.path.join(LORA_DIR, "*.safetensors")), key=sort_lora_key)
    assert lora_files, f"No LoRA found in {LORA_DIR}"
    print("Found checkpoints:", [os.path.basename(p) for p in lora_files])

    pipe = StableDiffusionPipeline.from_single_file(
        BASE_MODEL, torch_dtype=torch.float16
    ).to("cuda")
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.enable_attention_slicing()

    # 1) 先跑纯底模基准图 (w=0.0)，两张网格共用
    print("=== Generating base (w=0.0) ===")
    base_imgs = [gen_img(pipe, prompt) for _, prompt in PROMPTS]

    # 2) 生成 epoch x prompt 网格（固定权重 EPOCH_GRID_WEIGHT）
    epoch_cols = [base_imgs]
    epoch_col_labels = ["base w=0.0"]
    for lora_path in lora_files:
        tag = short_label(lora_path)
        print(f"=== Epoch grid: {tag} (w={EPOCH_GRID_WEIGHT}) ===")
        pipe.unload_lora_weights()
        pipe.load_lora_weights(lora_path, adapter_name="px")
        pipe.set_adapters(["px"], adapter_weights=[EPOCH_GRID_WEIGHT])
        col_imgs = [gen_img(pipe, prompt) for _, prompt in PROMPTS]
        epoch_cols.append(col_imgs)
        epoch_col_labels.append(f"{tag} w={EPOCH_GRID_WEIGHT}")

    # 转置成 [row=prompt][col=epoch]
    epoch_rows = [[epoch_cols[c][r] for c in range(len(epoch_cols))] for r in range(len(PROMPTS))]
    epoch_grid = make_grid(
        epoch_rows,
        row_labels=[p[0] for p in PROMPTS],
        col_labels=epoch_col_labels,
    )
    epoch_out = os.path.join(OUT_DIR, "epoch_x_prompt.png")
    epoch_grid.save(epoch_out)
    print(f"Saved -> {epoch_out}")

    # 3) 用最后一个 checkpoint（通常是 final）生成 prompt x weight 网格
    final_lora = lora_files[-1]
    print(f"=== Weight grid using {os.path.basename(final_lora)} ===")
    pipe.unload_lora_weights()
    pipe.load_lora_weights(final_lora, adapter_name="px")

    weight_rows = []
    for r, (name, prompt) in enumerate(PROMPTS):
        row = []
        for w in WEIGHTS:
            if w == 0.0:
                row.append(base_imgs[r])
            else:
                pipe.set_adapters(["px"], adapter_weights=[w])
                row.append(gen_img(pipe, prompt))
        weight_rows.append(row)

    weight_grid = make_grid(
        weight_rows,
        row_labels=[p[0] for p in PROMPTS],
        col_labels=[f"w={w}" for w in WEIGHTS],
    )
    weight_out = os.path.join(OUT_DIR, "prompt_x_weight.png")
    weight_grid.save(weight_out)
    print(f"Saved -> {weight_out}")


if __name__ == "__main__":
    main()