import os
import random
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import torch
from PIL import Image, ImageTk
from diffusers import EulerAncestralDiscreteScheduler, StableDiffusionPipeline

DEFAULT_BASE = "models/Counterfeit-V2.5_fp16.safetensors"
DEFAULT_LORA1 = "outputs/px_style_lora/px_style.safetensors"
OUT_DIR = "result"

DEFAULT_POS = "px_style, pixel art, hatsune miku, solo, upper body, outdoors, blue sky"
DEFAULT_NEG = (
    "lowres, bad anatomy, bad hands, blurry, worst quality, low quality, "
    "3d, realistic, photo, watermark, text, checkered background, grid background"
)

SIZE_PRESETS = {
    "512 x 512 (方图)": (512, 512),
    "512 x 640 (竖图)": (512, 640),
    "640 x 512 (横图)": (640, 512),
}

PIXEL_PRESETS = {"关闭 (原图)": 0, "128 px": 128, "96 px": 96, "64 px": 64}
COLOR_PRESETS = {"关闭": 0, "48 色": 48, "32 色": 32, "24 色": 24, "16 色": 16}


def apply_pixel_post(img: Image.Image, target_long: int, n_colors: int):
    """按长边等比 NEAREST 降采样 + 无抖动调色板量化 + 还原展示尺寸"""
    if target_long <= 0:
        return img, img
    w, h = img.size
    scale = target_long / max(w, h)
    tw, th = max(1, round(w * scale)), max(1, round(h * scale))
    small = img.resize((tw, th), Image.Resampling.NEAREST)
    if n_colors > 0:
        small = small.quantize(
            colors=n_colors,
            method=Image.Quantize.MEDIANCUT,
            dither=Image.Dither.NONE,
        ).convert("RGB")
    display = small.resize((w, h), Image.Resampling.NEAREST)
    return small, display


class PixelLoRAGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("SD1.5 + Multi-LoRA 像素画出图工具")
        self.root.geometry("1120x740")

        self.pipe = None
        self.loaded_base = None
        self.loaded_loras = ()  # ((name, path), ...)
        self.is_running = False

        # 当前批次缓存: list of dicts {"raw": PIL, "seed": int, "stamp": str}
        self.batch_items = []
        self.current_idx = 0
        self.preview_tk = None

        self._build_ui()

    def _build_ui(self):
        main = ttk.Frame(self.root, padding=10)
        main.pack(fill=tk.BOTH, expand=True)

        # 左侧参数栏
        left = ttk.Frame(main, width=520)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 12))
        left.pack_propagate(False)

        # 1. 模型与双 LoRA
        mf = ttk.LabelFrame(left, text="模型与多 LoRA", padding=8)
        mf.pack(fill=tk.X, pady=(0, 8))

        self.base_var = tk.StringVar(value=DEFAULT_BASE if os.path.exists(DEFAULT_BASE) else "")
        self.lora1_var = tk.StringVar(value=DEFAULT_LORA1 if os.path.exists(DEFAULT_LORA1) else "")
        self.lora1_w = tk.DoubleVar(value=0.90)
        self.lora2_var = tk.StringVar(value="")
        self.lora2_w = tk.DoubleVar(value=0.00)

        self._add_file_row(mf, "底模:", self.base_var, 0)
        self._add_lora_row(mf, "LoRA 1 (画风):", self.lora1_var, self.lora1_w, 1)
        self._add_lora_row(mf, "LoRA 2 (角色):", self.lora2_var, self.lora2_w, 2)

        # 2. 提示词
        pf = ttk.LabelFrame(left, text="提示词", padding=8)
        pf.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(pf, text="正向提示词 (Prompt):").pack(anchor=tk.W)
        self.pos_text = tk.Text(pf, height=4, wrap=tk.WORD)
        self.pos_text.insert("1.0", DEFAULT_POS)
        self.pos_text.pack(fill=tk.X, pady=(2, 6))

        ttk.Label(pf, text="负面提示词 (Negative):").pack(anchor=tk.W)
        self.neg_text = tk.Text(pf, height=3, wrap=tk.WORD)
        self.neg_text.insert("1.0", DEFAULT_NEG)
        self.neg_text.pack(fill=tk.X, pady=(2, 0))

        # 3. 采样参数
        sf = ttk.LabelFrame(left, text="生成参数", padding=8)
        sf.pack(fill=tk.X, pady=(0, 8))

        self.size_var = tk.StringVar(value="512 x 512 (方图)")
        self.steps_var = tk.IntVar(value=25)
        self.cfg_var = tk.DoubleVar(value=7.0)
        self.clip_var = tk.IntVar(value=2)
        self.seed_var = tk.IntVar(value=-1)
        self.batch_var = tk.IntVar(value=1)

        row1 = ttk.Frame(sf)
        row1.pack(fill=tk.X, pady=2)
        ttk.Label(row1, text="尺寸:").pack(side=tk.LEFT)
        ttk.Combobox(row1, textvariable=self.size_var, values=list(SIZE_PRESETS.keys()),
                     state="readonly", width=16).pack(side=tk.LEFT, padx=(4, 10))
        ttk.Label(row1, text="Steps:").pack(side=tk.LEFT)
        ttk.Spinbox(row1, from_=10, to=60, textvariable=self.steps_var, width=5).pack(side=tk.LEFT, padx=(4, 10))
        ttk.Label(row1, text="CFG:").pack(side=tk.LEFT)
        ttk.Spinbox(row1, from_=1.0, to=15.0, increment=0.5, textvariable=self.cfg_var, width=5).pack(side=tk.LEFT, padx=4)

        row2 = ttk.Frame(sf)
        row2.pack(fill=tk.X, pady=4)
        ttk.Label(row2, text="Seed (-1随机):").pack(side=tk.LEFT)
        ttk.Entry(row2, textvariable=self.seed_var, width=12).pack(side=tk.LEFT, padx=(4, 10))
        ttk.Label(row2, text="批量张数:").pack(side=tk.LEFT)
        ttk.Spinbox(row2, from_=1, to=8, textvariable=self.batch_var, width=5).pack(side=tk.LEFT, padx=(4, 10))
        ttk.Label(row2, text="Clip Skip:").pack(side=tk.LEFT)
        ttk.Spinbox(row2, from_=1, to=2, textvariable=self.clip_var, width=4).pack(side=tk.LEFT, padx=4)

        # 4. 像素后处理
        pxf = ttk.LabelFrame(left, text="像素网格与调色板后处理 (切换即实时预览)", padding=8)
        pxf.pack(fill=tk.X, pady=(0, 10))

        self.px_res_var = tk.StringVar(value="128 px")
        self.px_col_var = tk.StringVar(value="48 色")

        prow = ttk.Frame(pxf)
        prow.pack(fill=tk.X)
        ttk.Label(prow, text="像素网格:").pack(side=tk.LEFT)
        cb_res = ttk.Combobox(prow, textvariable=self.px_res_var, values=list(PIXEL_PRESETS.keys()),
                              state="readonly", width=12)
        cb_res.pack(side=tk.LEFT, padx=(4, 12))
        cb_res.bind("<<ComboboxSelected>>", lambda e: self._refresh_preview())

        ttk.Label(prow, text="量化色数:").pack(side=tk.LEFT)
        cb_col = ttk.Combobox(prow, textvariable=self.px_col_var, values=list(COLOR_PRESETS.keys()),
                              state="readonly", width=10)
        cb_col.pack(side=tk.LEFT, padx=(4, 10))
        cb_col.bind("<<ComboboxSelected>>", lambda e: self._refresh_preview())

        ttk.Button(prow, text="按当前后处理另存", command=self._resave_current).pack(side=tk.RIGHT)

        # 5. 操作按钮与状态
        bf = ttk.Frame(left)
        bf.pack(fill=tk.X, pady=(2, 6))
        self.gen_btn = ttk.Button(bf, text="开始生成", command=self._on_generate)
        self.gen_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        ttk.Button(bf, text="打开 result 文件夹", command=self._open_out_dir).pack(side=tk.RIGHT)

        self.status_var = tk.StringVar(value="就绪（首次生成会加载底模，约 5~10 秒）")
        ttk.Label(left, textvariable=self.status_var, foreground="#336699", wraplength=500).pack(anchor=tk.W)

        # 右侧预览区
        right = ttk.LabelFrame(main, text="出图预览", padding=8)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.preview_label = ttk.Label(right, text="点击左侧「开始生成」出图", anchor=tk.CENTER)
        self.preview_label.pack(fill=tk.BOTH, expand=True)

        nav = ttk.Frame(right)
        nav.pack(fill=tk.X, pady=(6, 0))
        ttk.Button(nav, text="◀ 上一张", command=lambda: self._step_preview(-1)).pack(side=tk.LEFT)
        self.info_var = tk.StringVar(value="0 / 0")
        ttk.Label(nav, textvariable=self.info_var).pack(side=tk.LEFT, padx=12)
        ttk.Button(nav, text="下一张 ▶", command=lambda: self._step_preview(1)).pack(side=tk.LEFT)
        ttk.Button(nav, text="锁定此图 Seed", command=self._lock_current_seed).pack(side=tk.RIGHT)

    def _add_file_row(self, parent, label, var, row):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky=tk.W, pady=3)
        ttk.Entry(parent, textvariable=var, width=42).grid(row=row, column=1, columnspan=2, sticky=tk.EW, padx=4)
        ttk.Button(parent, text="浏览", width=5,
                   command=lambda: self._pick_file(var)).grid(row=row, column=3, padx=2)
        parent.columnconfigure(1, weight=1)

    def _add_lora_row(self, parent, label, path_var, w_var, row):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky=tk.W, pady=3)
        ttk.Entry(parent, textvariable=path_var, width=28).grid(row=row, column=1, sticky=tk.EW, padx=4)
        w_lbl = ttk.Label(parent, text=f"{w_var.get():.2f}", width=4)
        w_lbl.grid(row=row, column=2, padx=(2, 0))
        scale = ttk.Scale(
            parent, from_=0.0, to=1.5, variable=w_var, length=75,
            command=lambda v, l=w_lbl: l.config(text=f"{float(v):.2f}"),
        )
        scale.grid(row=row, column=3, padx=2)
        ttk.Button(parent, text="浏览", width=5,
                   command=lambda: self._pick_file(path_var)).grid(row=row, column=4, padx=2)

    def _pick_file(self, var):
        p = filedialog.askopenfilename(filetypes=[("Safetensors / Checkpoint", "*.safetensors *.ckpt"), ("All", "*.*")])
        if p:
            var.set(p)

    def _open_out_dir(self):
        os.makedirs(OUT_DIR, exist_ok=True)
        os.startfile(os.path.abspath(OUT_DIR))

    def _on_generate(self):
        if self.is_running:
            return
        base_path = self.base_var.get().strip()
        if not base_path or not os.path.exists(base_path):
            messagebox.showerror("缺少底模", f"找不到底模文件：{base_path}")
            return

        self.is_running = True
        self.gen_btn.config(state=tk.DISABLED)
        threading.Thread(target=self._run_inference, daemon=True).start()

    def _ensure_pipeline(self, base_path: str, lora_specs: list):
        if self.pipe is None or self.loaded_base != base_path:
            self._set_status("正在加载 SD1.5 底模...")
            self.pipe = StableDiffusionPipeline.from_single_file(
                base_path, torch_dtype=torch.float16
            ).to("cuda")
            self.pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(self.pipe.scheduler.config)
            self.pipe.enable_attention_slicing()
            self.loaded_base = base_path
            self.loaded_loras = ()

        # 仅在 LoRA 文件列表变化时重新加载，改权重秒切
        active_key = tuple((name, path) for name, path, _ in lora_specs)
        if active_key != self.loaded_loras:
            self._set_status("正在挂载 LoRA 权重...")
            self.pipe.unload_lora_weights()
            for name, path, _ in lora_specs:
                self.pipe.load_lora_weights(path, adapter_name=name)
            self.loaded_loras = active_key

        if lora_specs:
            self.pipe.set_adapters(
                [x[0] for x in lora_specs],
                adapter_weights=[x[2] for x in lora_specs],
            )

    def _run_inference(self):
        try:
            os.makedirs(OUT_DIR, exist_ok=True)
            base_path = self.base_var.get().strip()
            pos = self.pos_text.get("1.0", tk.END).strip()
            neg = self.neg_text.get("1.0", tk.END).strip()
            w, h = SIZE_PRESETS[self.size_var.get()]
            steps = int(self.steps_var.get())
            cfg = float(self.cfg_var.get())
            clip_skip = int(self.clip_var.get())
            batch = max(1, int(self.batch_var.get()))
            seed_in = int(self.seed_var.get())
            px_res = PIXEL_PRESETS[self.px_res_var.get()]
            px_col = COLOR_PRESETS[self.px_col_var.get()]

            lora_specs = []
            for idx, (pvar, wvar) in enumerate([(self.lora1_var, self.lora1_w), (self.lora2_var, self.lora2_w)], 1):
                p = pvar.get().strip()
                weight = round(float(wvar.get()), 2)
                if p and weight > 0 and os.path.exists(p):
                    lora_specs.append((f"lora{idx}", p, weight))

            self._ensure_pipeline(base_path, lora_specs)

            new_items = []
            for i in range(batch):
                seed = random.randint(0, 2**31 - 1) if seed_in < 0 else (seed_in + i)
                self._set_status(f"正在生成第 {i + 1} / {batch} 张 (seed={seed})...")
                gen = torch.Generator("cuda").manual_seed(seed)
                raw = self.pipe(
                    prompt=pos,
                    negative_prompt=neg,
                    num_inference_steps=steps,
                    guidance_scale=cfg,
                    width=w,
                    height=h,
                    clip_skip=clip_skip,
                    generator=gen,
                ).images[0]

                stamp = time.strftime("%Y%m%d_%H%M%S")
                small, disp = apply_pixel_post(raw, px_res, px_col)
                disp.save(os.path.join(OUT_DIR, f"{stamp}_s{seed}_display.png"))
                if px_res > 0:
                    small.save(os.path.join(OUT_DIR, f"{stamp}_s{seed}_{px_res}px_{px_col}c.png"))

                new_items.append({"raw": raw, "seed": seed, "stamp": stamp})

            self.batch_items = new_items
            self.current_idx = 0
            self.root.after(0, self._refresh_preview)
            self._set_status(f"完成！已保存 {batch} 张到 {OUT_DIR}/")
        except Exception as e:
            self._set_status(f"出错：{e}")
            self.root.after(0, lambda err=e: messagebox.showerror("生成失败", str(err)))
        finally:
            self.is_running = False
            self.root.after(0, lambda: self.gen_btn.config(state=tk.NORMAL))

    def _refresh_preview(self):
        if not self.batch_items:
            return
        item = self.batch_items[self.current_idx]
        px_res = PIXEL_PRESETS[self.px_res_var.get()]
        px_col = COLOR_PRESETS[self.px_col_var.get()]
        _, disp = apply_pixel_post(item["raw"], px_res, px_col)

        # 适应预览区显示（保持 NEAREST 锐利像素边缘）
        show = disp.copy()
        show.thumbnail((540, 540), Image.Resampling.NEAREST)
        self.preview_tk = ImageTk.PhotoImage(show)
        self.preview_label.config(image=self.preview_tk, text="")
        self.info_var.set(f"{self.current_idx + 1} / {len(self.batch_items)}   |   Seed: {item['seed']}")

    def _resave_current(self):
        if not self.batch_items:
            return
        os.makedirs(OUT_DIR, exist_ok=True)
        item = self.batch_items[self.current_idx]
        px_res = PIXEL_PRESETS[self.px_res_var.get()]
        px_col = COLOR_PRESETS[self.px_col_var.get()]
        small, disp = apply_pixel_post(item["raw"], px_res, px_col)
        base_name = f"{item['stamp']}_s{item['seed']}_{px_res}px_{px_col}c"
        disp.save(os.path.join(OUT_DIR, f"{base_name}_display.png"))
        if px_res > 0:
            small.save(os.path.join(OUT_DIR, f"{base_name}_native.png"))
        self._set_status(f"已按新后处理参数另存：{base_name}")

    def _step_preview(self, delta: int):
        if not self.batch_items:
            return
        self.current_idx = (self.current_idx + delta) % len(self.batch_items)
        self._refresh_preview()

    def _lock_current_seed(self):
        if not self.batch_items:
            return
        self.seed_var.set(self.batch_items[self.current_idx]["seed"])
        self._set_status(f"已锁定 Seed = {self.seed_var.get()}")

    def _set_status(self, msg: str):
        self.root.after(0, lambda: self.status_var.set(msg))


if __name__ == "__main__":
    root = tk.Tk()
    PixelLoRAGUI(root)
    root.mainloop()