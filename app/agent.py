"""智能体编排：意图路由、混合检索、引用溯源问答、综述草稿与工具轨迹。"""

import json
import re
from datetime import datetime

from . import llm, store, vision
from .retrieval import HybridIndex, tokenize

LOG_FILE = store.DATA_DIR / "logs.json"
MAX_LOGS = 100

SENTENCE_SPLIT = re.compile(r"(?<=[。！？.!?；;])\s*")


def _log(entry: dict) -> None:
    logs = load_logs()
    logs.insert(0, {"time": store.now_iso(), **entry})
    store._atomic_write(LOG_FILE, json.dumps(logs[:MAX_LOGS], ensure_ascii=False, indent=2))


def load_logs() -> list[dict]:
    if not LOG_FILE.is_file():
        return []
    try:
        return json.loads(LOG_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []


def _build_index() -> HybridIndex:
    return HybridIndex(store.load_chunks())


def _locator(hit: dict) -> str:
    """生成人类可读的片段定位串，如“第 3 页 · 2 方法 · 第 5 段 · 字符 120-380”。"""
    parts = []
    if hit.get("page"):
        parts.append(f"第 {hit['page']} 页")
    if hit.get("section"):
        parts.append(hit["section"])
    parts.append(f"第 {hit.get('paragraph', 1)} 段")
    if hit.get("char_start") is not None and hit.get("char_end") is not None:
        span = f"字符 {hit['char_start']}-{hit['char_end']}"
        if hit.get("part"):
            span += f"（片段 {hit['part']}/{hit['part_total']}）"
        parts.append(span)
    return " · ".join(parts)


def _citations(hits: list[dict], snippet_limit: int = 240) -> list[dict]:
    out = []
    for i, hit in enumerate(hits, start=1):
        text = hit["text"].replace("\n", " ").strip()
        out.append({
            "number": i,
            "chunk_id": hit["chunk_id"],
            "doc_id": hit["doc_id"],
            "title": hit["title"],
            "kind": hit["kind"],
            "source": hit["source"],
            "section": hit.get("section", ""),
            "paragraph": hit.get("paragraph", 1),
            "page": hit.get("page"),
            "char_span": (
                {"start": hit.get("char_start"), "end": hit.get("char_end")}
                if hit.get("char_start") is not None else None
            ),
            "locator": _locator(hit),
            "tags": hit.get("tags", []),
            "score": hit["score"],
            "bm25": hit.get("bm25", 0.0),
            "vector": hit.get("vector", 0.0),
            "snippet": text[:snippet_limit] + ("…" if len(text) > snippet_limit else ""),
            "full_text": hit["text"],
        })
    return out


def _best_sentences(text: str, query: str, limit: int = 2) -> str:
    q_tokens = set(tokenize(query))
    sentences = [s.strip() for s in SENTENCE_SPLIT.split(text.replace("\n", " ")) if len(s.strip()) >= 8]
    if not sentences:
        return text[:260]
    scored = []
    for s in sentences:
        t_tokens = set(tokenize(s))
        overlap = len(q_tokens & t_tokens)
        scored.append((overlap, len(s), s))
    scored.sort(key=lambda x: (x[0], -abs(x[1] - 60)), reverse=True)
    return " ".join(s[2] for s in scored[:limit])


def answer(query: str, top_k: int = 5) -> dict:
    """带引用溯源的问答；无大模型时以抽取式证据直接作答，不编造内容。"""
    query = (query or "").strip()
    if not query:
        raise ValueError("问题不能为空")
    index = _build_index()
    hits = index.search(query, top_k=top_k)
    trace = ["kb.load_chunks", "retrieval.bm25", "retrieval.vector_ngram", "retrieval.rrf_fusion"]
    if not hits:
        result = {
            "mode": "abstain",
            "answer": "知识库中暂未找到与该问题相关的证据。可以先入库相关文献或笔记，或换用更具体的关键词（如 NDVI、变化检测、Otsu）。",
            "citations": [],
            "trace": trace + ["answer.abstain"],
        }
        _log({"action": "ask", "query": query, "mode": "abstain", "trace": result["trace"]})
        return result

    citations = _citations(hits)
    generated = None
    if llm.is_configured():
        trace.append("llm.generate")
        generated = llm.generate(query, citations)
    if generated:
        mode = "generative"
        text = generated
        trace.append("answer.cited_generation")
    else:
        mode = "extractive"
        parts = []
        for c in citations[:3]:
            snippet = _best_sentences(c["full_text"], query)
            parts.append(f"[{c['number']}] {snippet}")
        text = (
            "以下是知识库中与问题最相关的原文依据（本地离线抽取式回答，未接入大模型）：\n\n"
            + "\n\n".join(parts)
            + "\n\n结论请以上述带出处的证据为准，点击右侧引用可查看原文。"
        )
        trace.append("answer.extractive")

    result = {"mode": mode, "answer": text, "citations": citations, "trace": trace}
    _log({"action": "ask", "query": query, "mode": mode, "hits": len(citations), "trace": trace})
    return result


def search(query: str, top_k: int = 8, kinds: list[str] | None = None,
           tags: list[str] | None = None) -> dict:
    query = (query or "").strip()
    if not query:
        raise ValueError("检索词不能为空")
    hits = _build_index().search(query, top_k=top_k, kinds=kinds, tags=tags)
    trace = ["retrieval.bm25", "retrieval.vector_ngram", "retrieval.rrf_fusion"]
    _log({"action": "search", "query": query, "hits": len(hits), "trace": trace})
    return {"query": query, "results": _citations(hits, snippet_limit=300), "trace": trace}


def draft_survey(topic: str, top_k: int = 12) -> dict:
    """基于检索证据生成带引用的综述草稿骨架（不虚构未被检索到的事实）。"""
    topic = (topic or "").strip()
    if not topic:
        raise ValueError("综述主题不能为空")
    hits = _build_index().search(topic, top_k=top_k)
    trace = ["retrieval.hybrid_search", "survey.cluster_by_section", "survey.draft_with_citations"]
    if not hits:
        result = {
            "topic": topic,
            "markdown": f"# {topic} · 综述草稿\n\n> 知识库中暂无相关证据，无法生成有依据的草稿。请先入库文献或笔记。",
            "citations": [],
            "trace": trace + ["survey.abstain"],
        }
        _log({"action": "survey", "topic": topic, "hits": 0, "trace": result["trace"]})
        return result

    citations = _citations(hits, snippet_limit=400)
    buckets = {
        "研究背景与意义": ["定义", "原理", "意义", "背景", "概述", "特性"],
        "主要方法与技术路线": ["方法", "算法", "流程", "计算", "模型", "提取", "分割", "检测", "算子", "变换"],
        "数据与评价指标": ["数据", "指标", "精度", "评价", "波段", "配准", "预处理", "分辨率"],
        "关键结论与实践经验": ["结论", "优于", "适合", "应用", "效果", "常用", "建议"],
        "局限与待验证问题": ["局限", "不足", "注意", "误差", "噪声", "饱和", "泛化", "待"],
    }
    assigned: dict[str, list[dict]] = {k: [] for k in buckets}
    for c in citations:
        text = c["title"] + " " + c["full_text"]
        best_key, best_hits = None, 0
        for key, words in buckets.items():
            count = sum(text.count(w) for w in words)
            if count > best_hits:
                best_key, best_hits = key, count
        assigned[best_key or "关键结论与实践经验"].append(c)

    lines = [
        f"# {topic} · 综述草稿",
        "",
        f"> 由 GeoKB 依据本地知识库 {len(citations)} 条证据片段自动聚合，生成时间 {datetime.now().strftime('%Y-%m-%d %H:%M')}。",
        "> 每条要点均带引用编号，请对照原文核实后再用于报告或论文。",
        "",
    ]
    for section, items in assigned.items():
        lines.append(f"## {section}")
        if not items:
            lines.append("- 当前证据中未检索到该维度的明确表述，待补充文献。")
        else:
            for c in items[:4]:
                sentence = _best_sentences(c["full_text"], topic, limit=1)
                lines.append(f"- 《{c['title']}》{('· ' + c['section']) if c['section'] else ''}：{sentence} [{c['number']}]")
        lines.append("")

    lines.append("## 参考文献与证据来源")
    for c in citations:
        lines.append(f"- [{c['number']}] {c['title']} — {c['source']}（{c['locator']}）")
    result = {
        "topic": topic,
        "markdown": "\n".join(lines),
        "citations": citations,
        "trace": trace,
    }
    _log({"action": "survey", "topic": topic, "hits": len(citations), "trace": trace})
    return result


def inspect_vision(query: str, images: list[vision.ImageData]) -> dict:
    """视觉问答智能体：根据问题路由工具并返回结论、指标、可视化与轨迹。"""
    result = vision.route_vision(query, images)
    _log({"action": "vision", "query": query, "trace": result.get("trace", [])})
    return result
