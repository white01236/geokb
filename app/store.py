"""知识库文档与影像元数据的本地持久化、分块与种子语料加载。"""

import hashlib
import json
import math
import os
import re
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
KB_FILE = DATA_DIR / "kb.json"
IMAGES_DIR = DATA_DIR / "images"
CORPUS_FILE = DATA_DIR / "corpus.json"

KINDS = ("paper", "note", "experiment", "image")


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".geokb_", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def load_documents() -> list[dict]:
    if not KB_FILE.is_file():
        return []
    try:
        data = json.loads(KB_FILE.read_text(encoding="utf-8"))
        return data.get("documents", []) if isinstance(data, dict) else []
    except (json.JSONDecodeError, OSError):
        return []


def save_documents(documents: list[dict]) -> None:
    _atomic_write(KB_FILE, json.dumps({"documents": documents}, ensure_ascii=False, indent=2))


PARA_SPLIT = re.compile(r"\n\s*\n|\f")
_INLINE_WS = " \t\r\n"


def _paragraph_spans(text: str) -> list[tuple[int, int, str]]:
    """返回 (起始偏移, 结束偏移, 段落文本)，段落以空行或换页符（PDF 分页）分隔。"""
    spans: list[tuple[int, int, str]] = []
    i, n = 0, len(text)
    while i < n:
        while i < n and text[i] in _INLINE_WS:
            i += 1
        if i >= n:
            break
        start = i
        m = PARA_SPLIT.search(text, start)
        end = m.start() if m else n
        i = m.end() if m else n
        while end > start and text[end - 1] in _INLINE_WS:
            end -= 1
        if end > start:
            spans.append((start, end, text[start:end]))
    return spans


def _page_of(text: str, offset: int) -> int | None:
    """根据偏移前的换页符数量推导 1 起始页码；无换页符（纯文本）时返回 None。"""
    if "\f" not in text:
        return None
    return text.count("\f", 0, offset) + 1


def split_into_chunks(content: str, max_chars: int = 260, overlap: int = 40) -> list[dict]:
    """按标题和段落切分文本，保留章节标题、段落序号、页码与字符偏移，便于精确引用溯源。"""
    spans = _paragraph_spans(content)
    if not spans:
        return []

    chunks: list[dict] = []
    section = ""
    index = 0
    for p_no, (p_start, p_end, para) in enumerate(spans, start=1):
        lines = para.splitlines()
        if lines and re.match(r"^#{1,4}\s+", lines[0]):
            section = re.sub(r"^#{1,4}\s+", "", lines[0]).strip()
            body = "\n".join(lines[1:]).strip()
            if not body:
                continue
        else:
            body = para

        # 段落较长时按句子切片，并保留少量重叠避免语义断裂
        if len(body) <= max_chars:
            pieces = [body]
        else:
            sentences = re.split(r"(?<=[。！？.!?;；])\s*", body)
            pieces = []
            buf = ""
            for sentence in sentences:
                if not sentence:
                    continue
                if len(buf) + len(sentence) > max_chars and buf:
                    pieces.append(buf.strip())
                    tail = buf[-overlap:] if overlap > 0 else ""
                    buf = tail + sentence
                else:
                    buf += sentence
            if buf.strip():
                pieces.append(buf.strip())

        page = _page_of(content, p_start)
        multi = len(pieces) > 1
        for part_no, piece in enumerate(pieces, start=1):
            chunks.append({
                "chunk_id": f"c{index}",
                "paragraph": p_no,
                "section": section,
                "page": page,
                "char_start": p_start,
                "char_end": p_end,
                **({"part": part_no, "part_total": multi and len(pieces)} if multi else {}),
                "text": piece,
            })
            index += 1
    return chunks


def make_document(title: str, content: str, kind: str = "note", source: str = "",
                  tags: list[str] | None = None, sample: bool = False) -> dict:
    title = (title or "").strip()
    content = (content or "").strip()
    if not title or not content:
        raise ValueError("标题和内容不能为空")
    if kind not in KINDS:
        raise ValueError(f"不支持的文档类型：{kind}")
    tags = [str(t).strip() for t in (tags or []) if str(t).strip()]
    doc_id = "doc_" + uuid.uuid4().hex[:10]
    return {
        "id": doc_id,
        "title": title,
        "kind": kind,
        "source": source.strip() or "手动录入",
        "tags": tags,
        "content": content,
        "content_hash": content_fingerprint(content),
        "sample": sample,
        "created_at": now_iso(),
    }


def content_fingerprint(content: str) -> str:
    """文档内容指纹（sha1），用于导入去重。"""
    return hashlib.sha1(content.encode("utf-8")).hexdigest()


def find_duplicate(content_hash: str, exclude_id: str = "") -> dict | None:
    """按内容指纹查找已入库的重复文档；找不到返回 None。"""
    if not content_hash:
        return None
    for doc in load_documents():
        if doc.get("id") == exclude_id:
            continue
        if doc.get("content_hash") == content_hash:
            return doc
    return None


def add_document(doc: dict) -> dict:
    docs = load_documents()
    docs.insert(0, doc)
    save_documents(docs)
    return doc


def get_document(doc_id: str) -> dict | None:
    for doc in load_documents():
        if doc["id"] == doc_id:
            return doc
    return None


def delete_document(doc_id: str) -> bool:
    docs = load_documents()
    kept = [d for d in docs if d["id"] != doc_id]
    if len(kept) == len(docs):
        return False
    save_documents(kept)
    return True


def load_chunks(documents: list[dict] | None = None) -> list[dict]:
    docs = load_documents() if documents is None else documents
    result: list[dict] = []
    for doc in docs:
        if doc.get("kind") == "image":
            # 影像元信息同样进入文本检索，便于按影像说明问答
            text = "\n\n".join([
                doc.get("title", ""),
                doc.get("content", ""),
                "标签：" + "、".join(doc.get("tags", [])),
            ])
            result.append({
                "chunk_id": f"{doc['id']}#c0",
                "doc_id": doc["id"],
                "title": doc["title"],
                "kind": doc["kind"],
                "source": doc.get("source", ""),
                "tags": doc.get("tags", []),
                "section": "影像元数据",
                "paragraph": 1,
                "text": text.strip(),
            })
            continue
        for piece in split_into_chunks(doc.get("content", "")):
            result.append({
                "chunk_id": f"{doc['id']}#{piece['chunk_id']}",
                "doc_id": doc["id"],
                "title": doc["title"],
                "kind": doc.get("kind", "note"),
                "source": doc.get("source", ""),
                "tags": doc.get("tags", []),
                "section": piece["section"],
                "paragraph": piece["paragraph"],
                "page": piece.get("page"),
                "char_start": piece.get("char_start"),
                "char_end": piece.get("char_end"),
                "part": piece.get("part"),
                "text": (f"{piece['section']}\n" if piece["section"] else "") + piece["text"],
            })
    return result


def seed_corpus(force: bool = False) -> int:
    """首次启动导入内置示例笔记；force=True 时重复导入。"""
    docs = load_documents()
    if docs and not force:
        return 0
    if not CORPUS_FILE.is_file():
        return 0
    items = json.loads(CORPUS_FILE.read_text(encoding="utf-8")).get("documents", [])
    existing = {d["title"] for d in docs}
    added = 0
    for item in items:
        if item["title"] in existing:
            continue
        doc = make_document(
            title=item["title"],
            content=item["content"],
            kind=item.get("kind", "note"),
            source=item.get("source", "内置示例笔记（基础概念整理）"),
            tags=item.get("tags", []),
            sample=True,
        )
        add_document(doc)
        added += 1
    return added
