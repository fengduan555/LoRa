"""
build_px_style_dataset.py
为 SD1.5 像素画风 LoRA (px_style) 从 Danbooru 分批抓图、自动过滤脏图、
整数倍 NEAREST 放大并生成画风归因 Caption。

用法：
  1) 抓取并构建数据集：
     python build_px_style_dataset.py
  2) 人工删完不满意的 png 后，清理孤立的 txt 并统计数量：
     python build_px_style_dataset.py --clean-orphans
"""

import argparse
import math
import os
import time
from io import BytesIO
from pathlib import Path

import numpy as np
import requests
from PIL import Image
from tqdm import tqdm

# ==================== 可调配置 ====================
OUT_DIR = Path("data_px_style/2_px_style")
TRIGGER = "px_style"

TARGET_CHAR = 110       # 人物批次目标数量（人工终审后约留 70~90 张）
TARGET_SCENE = 70       # 场景批次目标数量（人工终审后约留 45~60 张）
MIN_SCORE = 20          # Danbooru 最低赞数
ALLOWED_RATINGS = {"g", "s"}  # 仅保留全年龄/轻微，避免 NSFW 干扰画风
MAX_PAGES_PER_BATCH = 60

# 如果本地挂了代理，可取消下面注释填入代理地址，或直接使用系统环境变量 HTTP_PROXY/HTTPS_PROXY
PROXIES = None
# PROXIES = {"http": "http://127.0.0.1:7890", "https": "http://127.0.0.1:7890"}

# 可选：有 Danbooru 账号可填入环境变量提升速率，匿名也能正常跑
DANBOORU_USER = os.getenv("DANBOORU_USER", "")
DANBOORU_API_KEY = os.getenv("DANBOORU_API_KEY", "")

# 整图直接排除的标签（动图、透明底、棋盘格、贴纸小人、漫画文字、UI等）
EXCLUDE_POST_TAGS = {
    "animated", "animated_gif", "animated_png", "video",
    "transparent_background", "checkered_background", "grid_background",
    "white_background", "simple_background", "grey_background",
    "sprite", "pixel_sprite", "game_sprite", "rpg_maker",
    "text", "english_text", "japanese_text", "chinese_text",
    "speech_bubble", "comic", "4koma", "2koma", "manga",
    "multiple_views", "character_sheet", "reference_sheet", "sprite_sheet",
    "ui", "health_bar", "status_bar", "dialogue_box", "border", "photo_frame",
    "watermark", "signature", "artist_name", "dated",
    "monochrome", "greyscale", "1bit", "game_boy", "virtual_boy",
}

# 生成 Caption 时必须删掉的「画风词」（让模型把像素质感 100% 绑定到 px_style）
STRIP_STYLE_TAGS = {
    "pixel_art", "pixelated", "pixel", "sprite", "pixel_sprite",
    "retro_artstyle", "8-bit", "16-bit", "32-bit", "oekaki", "dot_art",
    "aliasing", "lowres", "highres", "absurdres", "dithering",
    "limited_palette", "isometric", "chibi_pixel", "game_screenshot",
}

STYLE_SUBSTRINGS = ("pixel", "sprite", "8-bit", "16-bit", "oekaki")

HEADERS = {"User-Agent": "PixelStyleLoRADatasetBuilder/1.0"}
# =================================================


def fetch_posts(query_tags: str, page: int) -> list:
    params = {"tags": query_tags, "limit": 100, "page": page}
    auth = (DANBOORU_USER, DANBOORU_API_KEY) if DANBOORU_USER and DANBOORU_API_KEY else None
    resp = requests.get(
        "https://danbooru.donmai.us/posts.json",
        params=params,
        headers=HEADERS,
        proxies=PROXIES,
        auth=auth,
        timeout=20,
    )
    resp.raise_for_status()
    return resp.json()


def is_clean_post(post: dict, batch_type: str) -> bool:
    if not post.get("file_url"):
        return False
    if post.get("file_ext", "").lower() not in {"png", "jpg", "jpeg", "webp"}:
        return False
    if post.get("score", 0) < MIN_SCORE:
        return False
    if post.get("rating") not in ALLOWED_RATINGS:
        return False

    tags = set(post.get("tag_string", "").split())
    if tags & EXCLUDE_POST_TAGS:
        return False

    # 人物批次：只要单人，避免多主体混乱
    if batch_type == "char":
        if "solo" not in tags:
            return False
        if tags & {"2girls", "3girls", "multiple_girls", "multiple_boys", "crowd"}:
            return False

    return True


def is_dirty_image(img: Image.Image) -> tuple[bool, str]:
    # 1. 拒绝动图
    if getattr(img, "is_animated", False):
        return True, "animated"

    w, h = img.size
    min_side, max_side = min(w, h), max(w, h)
    # 2. 分辨率与长宽比过滤
    if min_side < 64:
        return True, "too_small"
    if max_side > 2048:
        return True, "too_large"
    if max_side / min_side > 1.8:
        return True, "extreme_aspect"

    # 3. 拒绝真实带透明通道的图（避免立绘/贴纸）
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = np.asarray(img.convert("RGBA"))
        transparent_ratio = (rgba[:, :, 3] < 250).mean()
        if transparent_ratio > 0.01:
            return True, "transparent_alpha"

    rgb = np.asarray(img.convert("RGB"))

    # 4. 提取四周 4px 边缘，检测「纯色贴纸底」和「灰白棋盘格底」
    b = 4
    border_pixels = np.concatenate([
        rgb[:b, :, :].reshape(-1, 3),
        rgb[-b:, :, :].reshape(-1, 3),
        rgb[:, :b, :].reshape(-1, 3),
        rgb[:, -b:, :].reshape(-1, 3),
    ], axis=0)

    # 4a. 单一纯色贴纸底检测（边缘 >85% 同色 且 全图 >55% 同色）
    colors, counts = np.unique(border_pixels, axis=0, return_counts=True)
    top_idx = np.argmax(counts)
    border_top_ratio = counts[top_idx] / len(border_pixels)
    if border_top_ratio > 0.85:
        dom_color = colors[top_idx]
        whole_ratio = np.all(rgb == dom_color, axis=2).mean()
        if whole_ratio > 0.55:
            return True, "flat_sticker_bg"

    # 4b. 灰白棋盘格背景检测（边缘前 2 种颜色占 >80%，且都是低饱和度灰白色）
    if len(counts) >= 2:
        top2_idx = np.argsort(counts)[-2:]
        top2_ratio = counts[top2_idx].sum() / len(border_pixels)
        top2_colors = colors[top2_idx].astype(np.int16)
        sat = top2_colors.max(axis=1) - top2_colors.min(axis=1)
        color_diff = np.abs(top2_colors[0] - top2_colors[1]).mean()
        if top2_ratio > 0.80 and np.all(sat < 15) and 10 < color_diff < 120:
            return True, "checkerboard_bg"

    return False, "ok"


def upscale_nearest_integer(img: Image.Image) -> Image.Image:
    rgb = img.convert("RGB")
    w, h = rgb.size
    max_side = max(w, h)
    if max_side < 512:
        scale = math.ceil(512 / max_side)
        # 控制放大后长边不超过 1024
        while max_side * scale > 1024 and scale > 1:
            scale -= 1
        if scale > 1:
            rgb = rgb.resize((w * scale, h * scale), Image.Resampling.NEAREST)
    return rgb


def build_caption(post: dict) -> str:
    # 仅保留角色词和通用内容词，自动丢弃 artist / meta 噪音
    raw_tags = (
        post.get("tag_string_character", "").split()
        + post.get("tag_string_general", "").split()
    )
    cleaned = []
    seen = set()
    for t in raw_tags:
        if t in STRIP_STYLE_TAGS or any(sub in t for sub in STYLE_SUBSTRINGS):
            continue
        readable = t.replace("_", " ").strip()
        if readable and readable not in seen:
            seen.add(readable)
            cleaned.append(readable)

    # 限制在 38 个 tag 以内，防止超出 CLIP 75 token 上限
    cleaned = cleaned[:38]
    return ", ".join([TRIGGER] + cleaned)


def collect_batch(query: str, batch_type: str, target_count: int, seen_ids: set):
    saved = 0
    stats = {}
    pbar = tqdm(total=target_count, desc=f"Batch [{batch_type}] ({query})")

    for page in range(1, MAX_PAGES_PER_BATCH + 1):
        if saved >= target_count:
            break
        try:
            posts = fetch_posts(query, page)
        except Exception as e:
            print(f"\n[WARN] page {page} fetch failed: {e}")
            time.sleep(2.0)
            continue

        if not posts:
            break

        for post in posts:
            if saved >= target_count:
                break
            pid = post["id"]
            if pid in seen_ids or not is_clean_post(post, batch_type):
                continue
            seen_ids.add(pid)

            try:
                img_resp = requests.get(
                    post["file_url"], headers=HEADERS, proxies=PROXIES, timeout=25
                )
                img_resp.raise_for_status()
                img = Image.open(BytesIO(img_resp.content))
                img.load()
            except Exception:
                stats["download_err"] = stats.get("download_err", 0) + 1
                continue

            dirty, reason = is_dirty_image(img)
            if dirty:
                stats[reason] = stats.get(reason, 0) + 1
                continue

            out_img = upscale_nearest_integer(img)
            caption = build_caption(post)

            stem = f"{batch_type}_{pid}"
            out_img.save(OUT_DIR / f"{stem}.png", format="PNG")
            (OUT_DIR / f"{stem}.txt").write_text(caption, encoding="utf-8")

            saved += 1
            pbar.update(1)
            time.sleep(0.4)

        time.sleep(0.6)

    pbar.close()
    print(f"[{batch_type}] 保存 {saved} 张，过滤统计: {stats}")


def clean_orphans():
    if not OUT_DIR.exists():
        print(f"目录不存在: {OUT_DIR}")
        return
    png_stems = {p.stem for p in OUT_DIR.glob("*.png")}
    removed = 0
    for txt in OUT_DIR.glob("*.txt"):
        if txt.stem not in png_stems:
            txt.unlink()
            removed += 1

    char_cnt = sum(1 for s in png_stems if s.startswith("char_"))
    scene_cnt = sum(1 for s in png_stems if s.startswith("scene_"))
    print(f"已清理孤立 txt: {removed} 个")
    print(f"当前有效样本: 共 {len(png_stems)} 张（人物 {char_cnt} / 场景 {scene_cnt}）")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--clean-orphans",
        action="store_true",
        help="人工删图后运行，自动删除没有对应 png 的孤立 txt",
    )
    args = parser.parse_args()

    if args.clean_orphans:
        clean_orphans()
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # 支持断点续抓：跳过目录里已有的 post_id
    seen_ids = set()
    for p in OUT_DIR.glob("*.png"):
        parts = p.stem.split("_")
        if len(parts) == 2 and parts[1].isdigit():
            seen_ids.add(int(parts[1]))

    collect_batch("pixel_art 1girl", "char", TARGET_CHAR, seen_ids)
    collect_batch("pixel_art scenery", "scene", TARGET_SCENE, seen_ids)
    print(f"\n抓取完成！请打开 {OUT_DIR} 肉眼过一遍删掉脏图，然后运行：")
    print("  python build_px_style_dataset.py --clean-orphans")


if __name__ == "__main__":
    main()