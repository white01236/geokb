"""离线混合检索：BM25 关键词 + 字符 n-gram TF-IDF 向量 + RRF 倒数排名融合。

说明：无需下载模型或调用外部 API；向量部分是基于哈希投影的确定性词法向量，
可捕捉字形与词序相似度，并非大模型语义向量。生产环境可替换为 embedding 模型。
"""

import hashlib
import math
import re
from collections import Counter, defaultdict

VECTOR_DIM = 512
RRF_K = 60

_TOKEN_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    """中英文混合分词：英文/数字整词 + 中文 bigram（单字中文保留单字）。"""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall((text or "").lower()):
        if "\u4e00" <= raw[0] <= "\u9fff":
            if len(raw) == 1:
                tokens.append(raw)
            else:
                tokens.extend(raw[i:i + 2] for i in range(len(raw) - 1))
        else:
            tokens.append(raw)
    return tokens


def _hash_bucket(token: str) -> tuple[int, int]:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "big")
    return value % VECTOR_DIM, 1 if (value >> 63) & 1 else -1


class HybridIndex:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.n = len(chunks)
        self.doc_tokens: list[list[str]] = [tokenize(c["text"] + " " + c["title"]) for c in chunks]
        self.doc_tf: list[Counter] = [Counter(t) for t in self.doc_tokens]
        self.lengths = [len(t) for t in self.doc_tokens]
        self.avgdl = sum(self.lengths) / self.n if self.n else 0.0
        self.df: Counter = Counter()
        for tf in self.doc_tf:
            for token in tf:
                self.df[token] += 1
        self.idf = {
            token: math.log(1 + (self.n - freq + 0.5) / (freq + 0.5))
            for token, freq in self.df.items()
        }
        self.vectors = [self._vectorize(tf) for tf in self.doc_tf]

    def _vectorize(self, tf: Counter) -> list[float]:
        vec = [0.0] * VECTOR_DIM
        for token, count in tf.items():
            idx, sign = _hash_bucket(token)
            weight = (1 + math.log(count)) * self.idf.get(token, 0.0)
            vec[idx] += sign * weight
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def bm25(self, query: str, top_k: int = 30) -> list[tuple[int, float]]:
        if not self.n:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        k1, b = 1.5, 0.75
        scores: list[tuple[int, float]] = []
        for i, tf in enumerate(self.doc_tf):
            score = 0.0
            for token in q_tokens:
                freq = tf.get(token, 0)
                if freq == 0:
                    continue
                idf = self.idf.get(token, 0.0)
                denom = freq + k1 * (1 - b + b * self.lengths[i] / (self.avgdl or 1.0))
                score += idf * freq * (k1 + 1) / denom
            if score > 0:
                scores.append((i, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def vector_search(self, query: str, top_k: int = 30) -> list[tuple[int, float]]:
        if not self.n:
            return []
        q_vec = self._vectorize(Counter(tokenize(query)))
        scores = [
            (i, sum(a * b for a, b in zip(q_vec, vec)))
            for i, vec in enumerate(self.vectors)
        ]
        scores = [(i, s) for i, s in scores if s > 0]
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def search(self, query: str, top_k: int = 6,
               kinds: list[str] | None = None,
               tags: list[str] | None = None) -> list[dict]:
        """RRF 融合两路结果，并支持类型/标签过滤。"""
        if not self.n or not (query or "").strip():
            return []
        pool = min(40, self.n)
        bm = self.bm25(query, pool)
        vec = self.vector_search(query, pool)

        fused: dict[int, float] = defaultdict(float)
        detail: dict[int, dict] = defaultdict(dict)
        for rank, (i, score) in enumerate(bm, start=1):
            fused[i] += 1.0 / (RRF_K + rank)
            detail[i]["bm25"] = round(score, 4)
            detail[i]["bm25_rank"] = rank
        for rank, (i, score) in enumerate(vec, start=1):
            fused[i] += 1.0 / (RRF_K + rank)
            detail[i]["vector"] = round(score, 4)
            detail[i]["vector_rank"] = rank

        results = []
        for i, score in sorted(fused.items(), key=lambda x: x[1], reverse=True):
            # 过滤仅靠个别通用词/哈希碰撞产生的弱命中，避免答非所问
            if detail[i].get("bm25", 0.0) < 2.8 and detail[i].get("vector", 0.0) < 0.12:
                continue
            chunk = self.chunks[i]
            if kinds and chunk.get("kind") not in kinds:
                continue
            if tags and not any(t in chunk.get("tags", []) for t in tags):
                continue
            results.append({
                "chunk_id": chunk["chunk_id"],
                "doc_id": chunk["doc_id"],
                "title": chunk["title"],
                "kind": chunk.get("kind", "note"),
                "source": chunk.get("source", ""),
                "tags": chunk.get("tags", []),
                "section": chunk.get("section", ""),
                "paragraph": chunk.get("paragraph", 1),
                "page": chunk.get("page"),
                "char_start": chunk.get("char_start"),
                "char_end": chunk.get("char_end"),
                "part": chunk.get("part"),
                "part_total": chunk.get("part_total"),
                "text": chunk["text"],
                "score": round(score, 5),
                "bm25": detail[i].get("bm25", 0.0),
                "vector": detail[i].get("vector", 0.0),
            })
            if len(results) >= top_k:
                break
        return results
