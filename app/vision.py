"""遥感影像 CV 分析工具集。

仅依赖 numpy；PNG / PGM / PPM 解码与 PNG 编码由标准库自行实现，
检测到 OpenCV 时自动启用其对更多格式（JPEG/TIFF 等）的支持。
"""

import base64
import io
import re
import struct
import zlib
from collections import deque
from pathlib import Path

import numpy as np

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None

MAX_PIXELS = 12_000_000
PREVIEW_MAX = 480


class ImageData:
    def __init__(self, array: np.ndarray, name: str = "image", bands: int = 1):
        self.array = np.asarray(array)
        self.name = name
        self.bands = bands

    @property
    def height(self) -> int:
        return int(self.array.shape[0])

    @property
    def width(self) -> int:
        return int(self.array.shape[1])

    @property
    def gray(self) -> np.ndarray:
        arr = self.array
        if arr.ndim == 2:
            return arr.astype(np.float64)
        if arr.shape[2] == 1:
            return arr[:, :, 0].astype(np.float64)
        return (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]).astype(np.float64)

    def summary(self) -> dict:
        return {
            "name": self.name,
            "width": self.width,
            "height": self.height,
            "bands": self.bands,
            "pixels": self.width * self.height,
        }


# ---------- 解码 ----------

def _unfilter_png(raw: bytes, width: int, height: int, bpp: int) -> np.ndarray:
    stride = width * bpp
    expected = height * (stride + 1)
    if len(raw) < expected:
        raise ValueError("PNG 数据不完整")
    out = np.zeros((height, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.int32)
    pos = 0
    for y in range(height):
        ftype = raw[pos]
        pos += 1
        line = np.frombuffer(raw[pos:pos + stride], dtype=np.uint8).astype(np.int32)
        pos += stride
        if ftype == 0:
            cur = line
        elif ftype == 1:
            cur = line.copy()
            for i in range(bpp, stride):
                cur[i] = (cur[i] + cur[i - bpp]) & 0xFF
        elif ftype == 2:
            cur = (line + prev) & 0xFF
        elif ftype == 3:
            cur = line.copy()
            for i in range(stride):
                left = cur[i - bpp] if i >= bpp else 0
                cur[i] = (cur[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            cur = line.copy()
            for i in range(stride):
                a = cur[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[i] = (cur[i] + pr) & 0xFF
        else:
            raise ValueError(f"不支持的 PNG 滤波类型：{ftype}")
        out[y] = cur.astype(np.uint8)
        prev = cur
    return out


def decode_png(data: bytes) -> np.ndarray:
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("不是有效的 PNG 文件")
    pos = 8
    width = height = depth = color_type = interlace = 0
    idat = bytearray()
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        ctype = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, depth, color_type, _, _, interlace = struct.unpack(">IIBBBBB", chunk)
        elif ctype == b"IDAT":
            idat.extend(chunk)
        elif ctype == b"IEND":
            break
    if depth != 8:
        raise ValueError(f"暂仅支持 8-bit PNG（当前 {depth}-bit）")
    if interlace != 0:
        raise ValueError("暂不支持隔行扫描 PNG")
    channels = {0: 1, 2: 3, 4: 2, 6: 4}.get(color_type)
    if channels is None:
        raise ValueError(f"不支持的 PNG 颜色类型：{color_type}")
    if width * height > MAX_PIXELS:
        raise ValueError("影像过大，请裁剪到 1200 万像元以内")
    flat = _unfilter_png(zlib.decompress(bytes(idat)), width, height, channels * depth // 8)
    arr = flat.reshape((height, width, channels))
    if channels == 1:
        return arr[:, :, 0]
    if channels == 2:
        return arr[:, :, 0]
    if channels == 4:
        return arr[:, :, :3]
    return arr[:, :, :3]


def _parse_pnm(data: bytes) -> np.ndarray:
    # P5/P6: 二进制 PGM/PPM，支持 # 注释
    pos = 0
    tokens = []
    while len(tokens) < 4:
        while pos < len(data) and data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            while pos < len(data) and data[pos:pos + 1] not in (b"\n", b"\r"):
                pos += 1
            continue
        start = pos
        while pos < len(data) and not data[pos:pos + 1].isspace():
            pos += 1
        tokens.append(data[start:pos])
    magic, w, h, maxval = tokens[0], int(tokens[1]), int(tokens[2]), int(tokens[3])
    pos += 1  # 单个空白分隔符
    channels = 3 if magic == b"P6" else 1
    if maxval != 255:
        raise ValueError("暂仅支持 8-bit PGM/PPM")
    if w * h > MAX_PIXELS:
        raise ValueError("影像过大")
    arr = np.frombuffer(data[pos:pos + w * h * channels], dtype=np.uint8)
    if arr.size != w * h * channels:
        raise ValueError("PGM/PPM 数据不完整")
    arr = arr.reshape((h, w, channels))
    return arr[:, :, 0] if channels == 1 else arr


def load_image(data: bytes, name: str = "image") -> ImageData:
    if cv2 is not None:
        buf = np.frombuffer(data, dtype=np.uint8)
        decoded = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        if decoded is not None:
            arr = np.asarray(decoded)
            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            if arr.ndim == 3:
                # OpenCV 通道序为 BGR(A)，需转回 RGB 保持与手写解码器一致
                if arr.shape[2] == 3:
                    arr = arr[:, :, ::-1]
                elif arr.shape[2] == 4:
                    arr = arr[:, :, [2, 1, 0, 3]][:, :, :3]
            bands = 1 if arr.ndim == 2 else arr.shape[2]
            return ImageData(arr, name, bands)
    if data.startswith(b"\x89PNG"):
        arr = decode_png(data)
    elif data[:2] in (b"P5", b"P6"):
        arr = _parse_pnm(data)
    else:
        raise ValueError("当前仅支持 PNG / PGM / PPM 格式；安装 opencv-python 后可支持 JPEG/TIFF 等")
    if arr.size > MAX_PIXELS:
        raise ValueError("影像过大，请裁剪到 1200 万像元以内")
    return ImageData(arr, name, 1 if arr.ndim == 2 else arr.shape[2])


# ---------- 编码（用于前端预览） ----------

def encode_png(arr: np.ndarray) -> str:
    """将 uint8 灰度或 RGB 数组编码为 base64 PNG data URL。"""
    a = np.asarray(arr)
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    if a.ndim == 2:
        h, w = a.shape
        color_type, raw = 0, b"".join(b"\x00" + a[y].tobytes() for y in range(h))
    else:
        h, w, c = a.shape
        color_type = 2 if c == 3 else 6
        raw = b"".join(b"\x00" + a[y].tobytes() for y in range(h))

    def chunk(tag: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _preview(arr: np.ndarray) -> str:
    a = np.asarray(arr)
    if a.ndim == 2:
        a = np.stack([a, a, a], axis=-1)
    elif a.shape[2] >= 3:
        a = a[:, :, :3]
    else:
        a = np.repeat(a[:, :, :1], 3, axis=2)
    h, w = a.shape[:2]
    scale = min(1.0, PREVIEW_MAX / max(h, w))
    if scale < 1.0:
        nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
        ys = (np.linspace(0, h - 1, nh)).astype(int)
        xs = (np.linspace(0, w - 1, nw)).astype(int)
        a = a[np.ix_(ys, xs)]
    return encode_png(a.astype(np.uint8))


# ---------- 分析算子 ----------

def basic_stats(img: ImageData) -> dict:
    gray = img.gray
    hist, _ = np.histogram(gray, bins=16, range=(0, 256))
    return {
        "tool": "vision.basic_stats",
        "image": img.summary(),
        "mean": round(float(gray.mean()), 2),
        "std": round(float(gray.std()), 2),
        "min": int(gray.min()),
        "max": int(gray.max()),
        "dark_ratio": round(float((gray < 32).mean()), 4),
        "bright_ratio": round(float((gray > 224).mean()), 4),
        "nodata_ratio": round(float((gray == 0).mean()), 4),
        "histogram_16": [int(v) for v in hist],
        "preview": _preview(img.array),
        "conclusion": f"{img.name} 尺寸 {img.width}×{img.height}、{img.bands} 波段，灰度均值 {gray.mean():.1f}、标准差 {gray.std():.1f}（对比度）。",
    }


def ndvi_analysis(nir: ImageData, red: ImageData) -> dict:
    if (nir.height, nir.width) != (red.height, red.width):
        raise ValueError("NIR 与 Red 波段尺寸不一致，请先配准或裁剪为相同大小")
    a = nir.gray.astype(np.float64)
    b = red.gray.astype(np.float64)
    denom = a + b
    valid = np.abs(denom) > 1e-6
    ndvi = np.zeros_like(a, dtype=np.float64)
    ndvi[valid] = (a[valid] - b[valid]) / denom[valid]
    v = ndvi[valid]
    if v.size == 0:
        raise ValueError("无有效像元（NIR + Red 全为 0）")
    ratios = {
        "water": float((v < 0).mean()),
        "bare": float(((v >= 0) & (v < 0.2)).mean()),
        "urban": float(((v >= 0.2) & (v < 0.5)).mean()),
        "vegetation": float((v >= 0.5).mean()),
    }
    # NDVI 伪彩：低值蓝棕、高值绿色
    norm = np.clip((ndvi + 0.2) / 1.0, 0, 1)
    rgb = np.stack([
        np.clip((1 - norm) * 180, 0, 255),
        np.clip(norm * 220, 0, 255),
        np.clip((1 - norm) * 140, 0, 255),
    ], axis=-1).astype(np.uint8)
    rgb[~valid] = 0
    return {
        "tool": "vision.ndvi",
        "image": nir.summary(),
        "valid_ratio": round(float(valid.mean()), 4),
        "mean": round(float(v.mean()), 4),
        "min": round(float(v.min()), 4),
        "max": round(float(v.max()), 4),
        "class_ratio": {k: round(val, 4) for k, val in ratios.items()},
        "preview": _preview(rgb),
        "conclusion": (
            f"NDVI 均值 {v.mean():.3f}，有效像元占 {valid.mean() * 100:.1f}%；"
            f"按常用阈值估算植被 {ratios['vegetation'] * 100:.1f}%、建成/稀疏 {ratios['urban'] * 100:.1f}%、"
            f"裸地 {ratios['bare'] * 100:.1f}%、水体 {ratios['water'] * 100:.1f}%。"
        ),
    }


def edge_analysis(img: ImageData) -> dict:
    g = img.gray
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = -g[:, :-2] + g[:, 2:]
    gy[1:-1, :] = -g[:-2, :] + g[2:, :]
    mag = np.sqrt(gx * gx + gy * gy)
    edge_mask = mag > max(40.0, float(np.percentile(mag, 88)))
    vis = np.clip(mag / max(1.0, float(mag.max())) * 255, 0, 255).astype(np.uint8)
    return {
        "tool": "vision.edges",
        "image": img.summary(),
        "gradient_mean": round(float(mag.mean()), 2),
        "gradient_max": round(float(mag.max()), 2),
        "edge_ratio": round(float(edge_mask.mean()), 4),
        "preview": _preview(vis),
        "conclusion": f"Sobel 梯度均值 {mag.mean():.1f}，强边缘像元占 {edge_mask.mean() * 100:.1f}%，可用于纹理与边界初筛。",
    }


def connected_components(mask: np.ndarray, min_area: int = 12, limit: int = 12) -> list[dict]:
    """4 邻域连通域标记，返回面积最大的若干对象（下采样后计算以保证响应速度）。"""
    h, w = mask.shape
    scale = min(1.0, 320 / max(h, w))
    if scale < 1.0:
        ys = np.linspace(0, h - 1, max(1, int(h * scale))).astype(int)
        xs = np.linspace(0, w - 1, max(1, int(w * scale))).astype(int)
        m = mask[np.ix_(ys, xs)]
        factor = (h / max(1, m.shape[0])) * (w / max(1, m.shape[1]))
    else:
        m = mask
        factor = 1.0
    seen = np.zeros_like(m, dtype=bool)
    found = []
    dirs = ((1, 0), (-1, 0), (0, 1), (0, -1))
    for y in range(m.shape[0]):
        for x in range(m.shape[1]):
            if not m[y, x] or seen[y, x]:
                continue
            q = deque([(y, x)])
            seen[y, x] = True
            pts = []
            while q:
                cy, cx = q.popleft()
                pts.append((cy, cx))
                for dy, dx in dirs:
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < m.shape[0] and 0 <= nx < m.shape[1] and m[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        q.append((ny, nx))
            area = len(pts) * factor
            if area < min_area:
                continue
            ys_p = [p[0] for p in pts]
            xs_p = [p[1] for p in pts]
            found.append({
                "area": round(area, 1),
                "bbox": [min(xs_p), min(ys_p), max(xs_p), max(ys_p)],
                "centroid": [round(sum(xs_p) / len(xs_p), 1), round(sum(ys_p) / len(ys_p), 1)],
            })
    found.sort(key=lambda d: d["area"], reverse=True)
    return found[:limit]


def blob_detection(img: ImageData, threshold: float | None = None) -> dict:
    g = img.gray
    thr = float(threshold) if threshold is not None else float(np.percentile(g, 90))
    mask = g >= thr
    blobs = connected_components(mask)
    vis = np.clip(g / max(1.0, float(g.max())) * 255, 0, 255).astype(np.uint8)
    vis3 = np.stack([vis, vis, vis], axis=-1)
    for b in blobs:
        x0, y0, x1, y1 = b["bbox"]
        # 在缩略预览上画线框
        sy, sx = vis3.shape[0] / max(1, g.shape[0]), vis3.shape[1] / max(1, g.shape[1])
        y0, y1 = int(y0 * sy), max(int(y1 * sy) + 1, int(y0 * sy) + 1)
        x0, x1 = int(x0 * sx), max(int(x1 * sx) + 1, int(x0 * sx) + 1)
        y0, y1 = min(y0, vis3.shape[0] - 1), min(y1, vis3.shape[0])
        x0, x1 = min(x0, vis3.shape[1] - 1), min(x1, vis3.shape[1])
        vis3[y0:y1, x0:x1 + 1, 0] = 255
        vis3[y0:y1, x0:x1 + 1, 1] = 60
        vis3[y0:y1, x0:x1 + 1, 2] = 60
    return {
        "tool": "vision.blobs",
        "image": img.summary(),
        "threshold": round(thr, 2),
        "mask_ratio": round(float(mask.mean()), 4),
        "count": len(blobs),
        "objects": blobs,
        "preview": _preview(vis3),
        "conclusion": f"阈值 {thr:.1f} 下检出 {len(blobs)} 个主要高亮连通区域，最大面积 {blobs[0]['area'] if blobs else 0} 像元。",
    }


def change_detection(before: ImageData, after: ImageData) -> dict:
    if (before.height, before.width) != (after.height, after.width):
        raise ValueError("两期影像尺寸不一致，请先配准并裁剪到相同范围")
    a, b = before.gray, after.gray
    diff = np.abs(a - b)
    threshold = max(25.0, float(np.percentile(diff, 92)))
    mask = diff >= threshold
    blobs = connected_components(mask, min_area=20)
    vis = np.clip(diff / max(1.0, float(diff.max())) * 255, 0, 255).astype(np.uint8)
    return {
        "tool": "vision.change_detection",
        "before": before.summary(),
        "after": after.summary(),
        "mean_abs_diff": round(float(diff.mean()), 2),
        "max_diff": round(float(diff.max()), 2),
        "threshold": round(threshold, 2),
        "changed_ratio": round(float(mask.mean()), 4),
        "mean_shift": round(float((after.gray - before.gray).mean()), 2),
        "regions": blobs,
        "preview": _preview(vis),
        "conclusion": (
            f"两期影像平均绝对差 {diff.mean():.1f}，显著变化像元占 {mask.mean() * 100:.1f}%，"
            f"识别出 {len(blobs)} 个主要变化区域；结果仅为差分初筛，正式业务需先做辐射归一化与精度验证。"
        ),
    }


def route_vision(query: str, images: list[ImageData]) -> dict:
    """按自然语言问题选择视觉工具，返回结论、指标和调用轨迹。"""
    if not images:
        raise ValueError("请先上传至少一张 PNG / PGM / PPM 影像")
    q = (query or "").lower()
    trace: list[str] = []

    if "变化" in q or "差分" in q or "对比两张" in q or "两期" in q:
        if len(images) < 2:
            raise ValueError("变化检测需要两张同尺寸影像（第一期与第二期）")
        trace.append("vision.change_detection")
        return {**change_detection(images[0], images[1]), "trace": trace}

    if "ndvi" in q or "植被" in q or "归一化植被" in q:
        if len(images) >= 2:
            trace.append("vision.ndvi(nir=image1, red=image2)")
            return {**ndvi_analysis(images[0], images[1]), "trace": trace}
        img = images[0]
        if img.bands >= 3:
            # RGB 近似：以 G 通道近似 NIR、R 通道作为 Red，明确标注为近似值
            nir = ImageData(img.array[:, :, 1], img.name + " (G≈NIR)", 1)
            red = ImageData(img.array[:, :, 0], img.name + " (R)", 1)
            trace.append("vision.ndvi(rgb_approx)")
            result = ndvi_analysis(nir, red)
            result["approximate"] = True
            result["notice"] = "当前为 RGB 三通道图，使用 G 通道近似 NIR 计算伪 NDVI；精确 NDVI 请上传 NIR 与 Red 两个单波段灰度图。"
            result["trace"] = trace
            return result
        raise ValueError("NDVI 需要 NIR 与 Red 两个波段：请一次上传两张单波段灰度图，或上传 RGB 影像使用近似估算")

    if "边缘" in q or "纹理" in q or "梯度" in q or "sobel" in q:
        trace.append("vision.edges")
        return {**edge_analysis(images[0]), "trace": trace}

    if "目标" in q or "亮斑" in q or "连通域" in q or "检测" in q or "面积" in q:
        trace.append("vision.blobs")
        return {**blob_detection(images[0]), "trace": trace}

    trace.append("vision.basic_stats")
    return {**basic_stats(images[0]), "trace": trace}
