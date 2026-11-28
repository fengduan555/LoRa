# 二次元像素风出图（SD1.5 + 双 LoRA + 像素后处理）

在预训练底模 **Counterfeit V2.5（SD1.5）** 上，叠加两个自训 **LoRA**，再做**像素化后处理**，生成「二次元像素风角色」。

- **画风 LoRA**：`outputs/px_style_lora/px_style.safetensors`（触发词 `px_style`）
- **角色 LoRA**：`outputs/miku_lora/`（触发词 `miku_px`，Miku 角色）
- **底模**：`models/Counterfeit-V2.5_fp16.safetensors`
- **后处理**：NEAREST 降采样到 128/96/64px + 调色板量化（48/32/24/16 色）

> 硬件：RTX 5060 Laptop 8GB / Windows。训练与推理均使用 `kohya_ss/venv`。

---

## 核心思路

1. **画风 LoRA（px_style）**：从 Danbooru 抓 `pixel_art` 图，过滤脏图、NEAREST 整数放大、caption **剥离画风词**并把像素质感绑定到触发词 `px_style`，训练得到"像素画风"。
2. **角色 LoRA（miku_px）**：用同一角色的多张图训练，绑定角色身份。
3. **像素后处理**：SD 直接出图偏"平涂动漫"；用 **NEAREST 降到低分辨率 + 调色板量化**，才是真正的像素观感（这一步是像素味的关键）。

> 三者叠加：`px_style`（风格）+ `miku_px`（角色）+ 后处理（像素网格/限色）= 稳定的像素二次元角色。

---

## 目录

```
LoRa/
├─ gui.py                    # 出图 GUI：双 LoRA + 后处理 + 批量/seed/实时预览
├─ run_gui.bat               # 一键启动 GUI（用 kohya venv 的 python）
├─ gen_test.py               # 命令行出测试图
│
├─ build_px_style_dataset.py # 抓取/清洗像素画风数据集 → data_px_style
├─ train_px_style.bat        # 训练画风 LoRA (px_style)
├─ eval_px_style.py          # 画风 LoRA：epoch×prompt / prompt×weight 网格
├─ test_pixel.py             # 后处理对比：raw vs 128px vs 48c vs 32c
│
├─ train_miku.bat            # 训练角色 LoRA (miku_px)
├─ eval_lora.py              # 角色 LoRA：prompt×weight / epoch×prompt 网格
│
├─ data_miku/1_miku_px/      # 角色数据集（图片 + .txt caption）
├─ data_px_style/2_px_style/ # 画风数据集（图片 + .txt caption）
├─ models/                   # 底模
├─ outputs/
│  ├─ miku_lora/             # 角色 LoRA + samples
│  └─ px_style_lora/         # 画风 LoRA
├─ result/                   # GUI 出图 + 评测网格
├─ logs/                     # 训练日志
└─ kohya_ss/                 # LoRA 训练工具（独立 venv）
```

---

## 环境

所有训练与出图使用 **`kohya_ss/venv`**（`run_gui.bat` 已指向它）：

- Python 3.11，torch **2.7.0+cu128**（支持 RTX 50 系 sm_120）
- **diffusers 0.32.2 + transformers 4.54.1**（⚠️ 必须 `transformers<5`，否则报 `CLIPTextModel.text_model`）
- accelerate / peft / bitsandbytes / xformers / tensorboard

---

## 快速开始

### 1) 出图 GUI（推荐）
```bat
run_gui.bat
```
界面支持：
- **双 LoRA**：LoRA1=画风（px_style），LoRA2=角色（miku_px），各自权重滑块
- Prompt / Negative / 尺寸 / Steps / CFG / Clip Skip / Seed(-1随机) / 批量张数
- **像素后处理**：像素网格（128/96/64）+ 调色板（48/32/24/16），**切换即实时预览**
- 保存到 `result/`：`*_display.png`（放大展示）+ `*_<res>px_<colors>c.png`（原生像素图）

**推荐组合**：
```
Base   = models/Counterfeit-V2.5_fp16.safetensors
LoRA1  = outputs/px_style_lora/px_style.safetensors     权重 0.9   (画风)
LoRA2  = outputs/miku_lora/miku_px-000006.safetensors   权重 0.6   (角色，选干净中期)
Prompt = px_style, pixel art, hatsune miku, solo, upper body, ...
后处理  = 128px + 48色
Steps 25 / CFG 7 / clip_skip 2
```

### 2) 命令行出图
```bat
D:\LoRa\kohya_ss\venv\Scripts\python.exe gen_test.py
```

### 3) 训练画风 LoRA
```bat
:: 1. 构建数据集（抓 pixel_art 1girl / scenery，自动清洗/放大/生成 caption）
kohya_ss\venv\Scripts\python.exe build_px_style_dataset.py
:: 2. 人工删脏图后清理孤立 txt
kohya_ss\venv\Scripts\python.exe build_px_style_dataset.py --clean-orphans
:: 3. 训练
train_px_style.bat
```

### 4) 训练角色 LoRA
```bat
train_miku.bat
```

### 5) 评测
```bat
:: 画风 LoRA 网格
kohya_ss\venv\Scripts\python.exe eval_px_style.py
:: 后处理对比
kohya_ss\venv\Scripts\python.exe test_pixel.py
:: 角色 LoRA 网格
kohya_ss\venv\Scripts\python.exe eval_lora.py
```

---

## 数据集格式（kohya）

```
data_xxx/
└─ <repeats>_<触发词>/     # 例：1_miku_px、2_px_style
   ├─ xxxx.png             # 512×512（或整数倍放大）
   └─ xxxx.txt             # caption，如：miku_px, long_hair, smile, ...
```

- **画风数据集**：caption 会剥离 `pixel_art/sprite/8-bit/...` 等画风词，把像素风绑定到 `px_style`。
- **角色数据集**：caption = 触发词 + 属性；避免与角色矛盾的特征词。

---

## 训练参数（kohya，8GB 可跑）

**画风 LoRA（px_style）**：dim16/alpha8、10 epoch、bucket(256–640)、`min_snr_gamma=5`、`noise_offset=0.03`、`shuffle_caption`、`keep_tokens=1`、AdamW8bit、cosine、fp16、gradient checkpointing、clip_skip=2。

**角色 LoRA（miku_px）**：dim16/alpha8、12 epoch、batch1×accum4、512px、AdamW8bit、cosine、clip_skip=2。

---

## 评测结论（经验）

- **后处理是像素味的关键**：raw 512 偏平涂动漫，**NEAREST 降到 128 + 调色板量化**后才是像样的像素画；48 色比 32 色更保细节。
- **画风 LoRA 单独偏弱**：推理时 prompt 保留 `pixel art`，或把 `px_style` 权重提到 1.0–1.1。
- **角色 LoRA**：`miku_px` 在 0.6–0.8 权重下换装正常、脸不崩；>0.9 会过度像素化/污染非触发词角色。
- **双 LoRA 组合**：px_style + miku_px + 后处理 = 最佳成品。

---

## 跨机器移植

1. 目标机：Windows + NVIDIA GPU + 较新驱动。
2. **重建环境**（venv 不可直接拷贝）：
   `torch(cu128)`、`diffusers==0.32.2`、`transformers==4.54.1`、`peft`、`accelerate`。
3. 拷贝：代码 + `models/Counterfeit-V2.5_fp16.safetensors`(2G) + `outputs/px_style_lora/px_style.safetensors` + `outputs/miku_lora/miku_px-*.safetensors`。
4. 把 `run_gui.bat` 改为：
```bat
@echo off
cd /d %~dp0
python gui.py
```

---

## 已知限制 / 提示

- SD 模型直接出图偏"厚涂动漫"，像素感需**后处理**兑现。
- 画风 LoRA 越训越"像素"但后期 epoch 高权重会 glitch；建议用中前期（e2–e6）或中等权重。
- 高权重（>0.9）会让角色 LoRA 污染非触发词角色；生成其它角色时把对应权重调 0 或卸载。
- 训练数据来自 Danbooru/Pixiv，**版权属原作者，仅供学习研究**；发布请用授权清晰的数据。
