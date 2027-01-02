"""本地文件导入：Markdown / TXT / 文本型 PDF（纯标准库，零额外依赖）。

PDF 提取针对常见文本流（FlateDecode + Tj/TJ）实现，支持扫描件以外的论文摘要、
课件与导出文本；使用自定义 CMap / 字体编码的 PDF 可能乱码，可先复制文本入库。
"""

import base64
import re
import zlib
from pathlib import Path

from . import store

MAX_FILE_BYTES = 5 * 1024 * 1024
TEXT_SUFFIXES = {".md", ".markdown", ".txt"}
SUPPORTED_SUFFIXES = TEXT_SUFFIXES | {".pdf"}


def _decode_text(raw: bytes) -> str:
    for enc in ("utf-8-sig", "gb18030", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace")


def _parse_pdf_string(data: bytes) -> str:
    """解码 PDF 字符串（十六进制或字面量），处理基础转义与 UTF-16BE。"""
    if data.startswith(b"\xfe\xff"):
        return data[2:].decode("utf-16-be", errors="replace")
    if data.startswith(b"\xff\xfe"):
        return data[2:].decode("utf-16-le", errors="replace")
    return _decode_text(data)


def _unescape_literal(raw: bytes) -> bytes:
    out = bytearray()
    i = 0
    simple = {b"n": b"\n", b"r": b"\r", b"t": b"\t", b"b": b"\b", b"f": b"\f",
              b"(": b"(", b")": b")", b"\\": b"\\"}
    while i < len(raw):
        ch = raw[i:i + 1]
        if ch == b"\\" and i + 1 < len(raw):
            nxt = raw[i + 1:i + 2]
            if nxt in simple:
                out += simple[nxt]
                i += 2
                continue
            if nxt.isdigit():
                octal = raw[i + 1:i + 4]
                m = re.match(rb"[0-7]{1,3}", octal)
                if m:
                    out.append(int(m.group(), 8) & 0xFF)
                    i += 1 + len(m.group())
                    continue
            if nxt == b"\r":
                i += 3 if raw[i + 2:i + 3] == b"\n" else 2
                continue
            if nxt == b"\n":
                i += 2
                continue
            out += nxt
            i += 2
        else:
            out += ch
            i += 1
    return bytes(out)


def _extract_strings_from_operand(operand: bytes) -> list[bytes]:
    """从 Tj 的操作数或 TJ 的数组中取出所有 PDF 字符串。"""
    strings = []
    i = 0
    while i < len(operand):
        if operand[i:i + 1] == b"(":
            depth, start, j = 1, i + 1, i + 1
            while j < len(operand) and depth:
                c = operand[j:j + 1]
                if c == b"\\":
                    j += 2
                    continue
                if c == b"(":
                    depth += 1
                elif c == b")":
                    depth -= 1
                j += 1
            strings.append(_unescape_literal(operand[start:j - 1]))
            i = j
        elif operand[i:i + 1] == b"<" and operand[i + 1:i + 2] != b"<":
            end = operand.find(b">", i + 1)
            if end < 0:
                break
            hexpart = re.sub(rb"\s+", b"", operand[i + 1:end])
            if len(hexpart) % 2:
                hexpart += b"0"
            try:
                strings.append(bytes.fromhex(hexpart.decode("ascii")))
            except ValueError:
                pass
            i = end + 1
        else:
            i += 1
    return strings


def _pdf_page_number(raw: bytes, stream_start: int) -> int:
    """按流之前出现的 /Type /Page（非 /Pages）对象数估计该内容流所属页码。"""
    markers = re.findall(rb"/Type\s*/Page(?![\w])", raw[:stream_start])
    return max(1, len(markers))


def extract_pdf_text(raw: bytes) -> str:
    """提取文本型 PDF 中的可见文本，按 BT/ET 文本块与换行操作还原段落。

    页与页之间以换页符 \\f 分隔，供分块时推导段落所在页码。
    """
    page_lines: dict[int, list[str]] = {}
    for match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.S):
        header = raw[max(0, match.start() - 400):match.start()]
        data = match.group(1)
        if b"/FlateDecode" in header:
            try:
                data = zlib.decompress(data)
            except zlib.error:
                continue
        elif b"/DCTDecode" in header or b"/JPXDecode" in header:
            continue  # 图像流
        if b"BT" not in data:
            continue
        page_no = _pdf_page_number(raw, match.start())
        lines = page_lines.setdefault(page_no, [])
        for block in re.finditer(rb"\bBT\b(.*?)\bET\b", data, re.S):
            content = block.group(1)
            line_parts: list[str] = []
            # 按行解析，保留 Td / TD / T* 的换行与 Tj / TJ 的文本
            for token_line in content.splitlines():
                if re.search(rb"\bT[dD]\*?\b", token_line) and line_parts:
                    lines.append("".join(line_parts))
                    line_parts = []
                idx = token_line.find(b"TJ")
                if idx >= 0:
                    start = token_line.rfind(b"[", 0, idx)
                    if start >= 0:
                        parts = [_parse_pdf_string(s) for s in _extract_strings_from_operand(token_line[start:idx])]
                        line_parts.append("".join(parts))
                        continue
                idx = token_line.find(b"Tj")
                if idx >= 0:
                    before = token_line[:idx].rstrip()
                    strings = _extract_strings_from_operand(before)
                    if strings:
                        line_parts.append(_parse_pdf_string(strings[-1]))
            if line_parts:
                lines.append("".join(line_parts))

    pages: list[str] = []
    for page_no in sorted(page_lines):
        cleaned: list[str] = []
        for line in page_lines[page_no]:
            line = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", line).strip()
            if line and any("\u4e00" <= ch <= "\u9fff" or ch.isalnum() for ch in line):
                cleaned.append(line)
        # 合并连续重复行
        dedup: list[str] = []
        for line in cleaned:
            if dedup and dedup[-1] == line:
                continue
            dedup.append(line)
        if dedup:
            pages.append("\n\n".join(dedup))
    return "\f".join(pages).strip()


def parse_front_matter(text: str) -> tuple[str, list[str], str]:
    """解析 Markdown YAML front matter 中的 title / tags，并提取一级标题作为备选标题。"""
    title, tags, body = "", [], text
    fm = re.match(r"^---\s*\n(.*?)\n---\s*\n?", text, re.S)
    if fm:
        body = text[fm.end():]
        for line in fm.group(1).splitlines():
            m = re.match(r"^\s*(title|tags)\s*:\s*(.+)$", line, re.I)
            if not m:
                continue
            key, val = m.group(1).lower(), m.group(2).strip().strip('"\'')
            if key == "title":
                title = val
            elif key == "tags":
                tags = [t.strip().strip('"\'') for t in re.split(r"[,，]", val.strip("[]")) if t.strip()]
    if not title:
        head = re.search(r"^#{1,4}\s+(.+)$", body, re.M)
        if head:
            title = head.group(1).strip()
    return title, tags, body.strip()


def extract_text(raw: bytes, filename: str) -> tuple[str, str, list[str]]:
    """返回 (标题, 正文, 标签)。"""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"不支持的文件格式：{suffix or '无后缀'}（支持 md / txt / pdf）")
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError("文件超过 5MB 上限")
    if suffix == ".pdf":
        text = extract_pdf_text(raw)
        if not text:
            raise ValueError("未能从 PDF 中提取文本（可能是扫描件或自定义字体编码）")
        title = Path(filename).stem
        return title, text, []
    text = _decode_text(raw)
    fm_title, fm_tags, body = parse_front_matter(text)
    return fm_title or Path(filename).stem, body, fm_tags


def import_bytes(raw: bytes, filename: str, kind: str = "paper",
                 tags: list[str] | None = None, source: str = "") -> dict:
    """将上传文件内容解析入库，返回文档对象；内容与已入库文档重复时不再新增，
    返回已存在的文档并带 duplicate 标记。"""
    title, content, fm_tags = extract_text(raw, filename)
    fingerprint = store.content_fingerprint(content)
    existing = store.find_duplicate(fingerprint)
    if existing is not None:
        return {**existing, "duplicate": True}
    merged_tags = list(dict.fromkeys(list(fm_tags) + list(tags or [])))
    doc = store.make_document(
        title=title,
        content=content,
        kind=kind,
        source=source.strip() or f"文件导入：{filename}",
        tags=merged_tags,
    )
    store.add_document(doc)
    return doc


def decode_upload(data: str) -> bytes:
    """解码 data URL 或纯 base64 字符串。"""
    if not data:
        raise ValueError("文件内容为空")
    if "," in data and data.strip().startswith("data:"):
        data = data.split(",", 1)[1]
    try:
        raw = base64.b64decode(data, validate=False)
    except Exception as exc:
        raise ValueError("文件 base64 解码失败") from exc
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError("文件超过 5MB 上限")
    return raw
