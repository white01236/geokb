"""GeoKB 个人知识库智能体 —— 零第三方 Web 框架本地服务器。

启动：python server.py
访问：http://127.0.0.1:8000
"""

import base64
import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from app import agent, importer, llm, store, vision

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
MAX_BODY = 10 * 1024 * 1024


def _decode_data_url(value: str) -> bytes:
    if not value:
        raise ValueError("影像数据为空")
    if "," in value and value.strip().startswith("data:"):
        value = value.split(",", 1)[1]
    try:
        return base64.b64decode(value, validate=False)
    except Exception as exc:
        raise ValueError("影像 base64 解码失败") from exc


def _load_stored_image(doc: dict) -> vision.ImageData:
    filename = doc.get("filename")
    path = (store.IMAGES_DIR / filename) if filename else None
    if path is None or not path.is_file():
        raise ValueError(f"影像文件缺失：{filename or doc['id']}")
    return vision.load_image(path.read_bytes(), doc["title"])


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print(f"[{self.log_date_time_string()}] {fmt % args}")

    def _send_json(self, payload: dict, status: int = HTTPStatus.OK):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path):
        if not path.is_file():
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return
        mime = {
            ".html": "text/html; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".js": "application/javascript; charset=utf-8",
            ".svg": "image/svg+xml",
        }.get(path.suffix, "application/octet-stream")
        body = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_BODY:
            raise ValueError("请求体为空或超过 10MB")
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/health":
            chunks = store.load_chunks()
            docs = store.load_documents()
            self._send_json({
                "status": "ok",
                "documents": len(docs),
                "images": sum(1 for d in docs if d.get("kind") == "image"),
                "chunks": len(chunks),
                "capabilities": {
                    "hybrid_retrieval": True,
                    "citation_qa": True,
                    "survey_draft": True,
                    "opencv": vision.cv2 is not None,
                    "llm_generation": llm.is_configured(),
                },
                "image_formats": ["PNG", "PGM", "PPM"] + (["JPEG", "TIFF"] if vision.cv2 else []),
            })
            return
        if path == "/api/documents":
            docs = store.load_documents()
            chunks = store.load_chunks()
            counts: dict[str, int] = {}
            for c in chunks:
                counts[c["doc_id"]] = counts.get(c["doc_id"], 0) + 1
            self._send_json({
                "documents": [
                    {
                        "id": d["id"], "title": d["title"], "kind": d["kind"],
                        "source": d["source"], "tags": d["tags"], "created_at": d["created_at"],
                        "sample": d.get("sample", False), "chunks": counts.get(d["id"], 0),
                        "preview": d.get("preview", ""),
                        "summary": d.get("summary", ""),
                    }
                    for d in docs
                ]
            })
            return
        if path.startswith("/api/documents/"):
            doc = store.get_document(path.split("/")[-1])
            if doc is None:
                self._send_json({"error": "文档不存在"}, HTTPStatus.NOT_FOUND)
            else:
                self._send_json(doc)
            return
        if path == "/api/logs":
            self._send_json({"logs": agent.load_logs()})
            return
        if path == "/api/stats":
            docs = store.load_documents()
            chunks = store.load_chunks()
            kinds: dict[str, int] = {}
            tags: dict[str, int] = {}
            for d in docs:
                kinds[d["kind"]] = kinds.get(d["kind"], 0) + 1
                for t in d.get("tags", []):
                    tags[t] = tags.get(t, 0) + 1
            self._send_json({
                "documents": len(docs),
                "chunks": len(chunks),
                "chars": sum(len(d.get("content", "")) for d in docs),
                "by_kind": kinds,
                "top_tags": sorted(tags.items(), key=lambda x: (-x[1], x[0]))[:20],
                "supported_formats": sorted(importer.SUPPORTED_SUFFIXES),
            })
            return

        if path in ("/", "/index.html"):
            self._send_file(STATIC_DIR / "index.html")
            return
        if path.startswith("/static/"):
            target = (STATIC_DIR / path[len("/static/"):]).resolve()
            if target.is_relative_to(STATIC_DIR.resolve()):
                self._send_file(target)
            else:
                self._send_json({"error": "forbidden"}, HTTPStatus.FORBIDDEN)
            return
        self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    def do_DELETE(self):
        path = urlparse(self.path).path
        if path.startswith("/api/documents/"):
            doc_id = path.split("/")[-1]
            doc = store.get_document(doc_id)
            if doc is None:
                self._send_json({"error": "文档不存在"}, HTTPStatus.NOT_FOUND)
                return
            if store.delete_document(doc_id):
                filename = doc.get("filename")
                if filename:
                    image_path = store.IMAGES_DIR / filename
                    if image_path.is_file():
                        image_path.unlink()
                self._send_json({"deleted": doc_id})
            return
        self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            data = self._read_json()
            if path == "/api/documents":
                doc = store.make_document(
                    title=data.get("title", ""),
                    content=data.get("content", ""),
                    kind=data.get("kind", "note"),
                    source=data.get("source", ""),
                    tags=data.get("tags", []),
                )
                existing = store.find_duplicate(doc["content_hash"])
                if existing is not None:
                    self._send_json({"document": existing, "duplicate": True})
                    return
                store.add_document(doc)
                self._send_json({"document": doc, "chunks": len(store.split_into_chunks(doc["content"]))}, HTTPStatus.CREATED)
                return

            if path == "/api/import/file":
                filename = (data.get("filename") or "").strip()
                raw = importer.decode_upload(data.get("data", ""))
                doc = importer.import_bytes(
                    raw, filename,
                    kind=data.get("kind", "paper"),
                    tags=data.get("tags", []),
                    source=data.get("source", ""),
                )
                is_dup = bool(doc.pop("duplicate", False))
                self._send_json({
                    "document": doc,
                    "duplicate": is_dup,
                    "chunks": len(store.split_into_chunks(doc["content"])),
                    "format": Path(filename).suffix.lower(),
                }, HTTPStatus.CREATED if not is_dup else HTTPStatus.OK)
                return

            if path == "/api/import-corpus":
                added = store.seed_corpus(force=True)
                self._send_json({"added": added, "total": len(store.load_documents())})
                return

            if path == "/api/images":
                name = (data.get("name") or "未命名影像").strip()
                raw = _decode_data_url(data.get("data", ""))
                img = vision.load_image(raw, name)
                stats = vision.basic_stats(img)
                doc = store.make_document(
                    title=name,
                    content=(data.get("description") or "").strip() or "遥感影像入库，等待补充解译说明。",
                    kind="image",
                    source=data.get("source") or "影像上传",
                    tags=list(dict.fromkeys(list(data.get("tags", [])) + ["影像", f"{img.width}x{img.height}"])),
                )
                suffix = ".png" if raw.startswith(b"\x89PNG") else ".pgm"
                store.IMAGES_DIR.mkdir(parents=True, exist_ok=True)
                image_path = store.IMAGES_DIR / f"{doc['id']}{suffix}"
                image_path.write_bytes(raw)
                doc.update({
                    "filename": f"{doc['id']}{suffix}",
                    "preview": stats["preview"],
                    "summary": stats["conclusion"],
                    "stats": {k: v for k, v in stats.items() if k != "preview"},
                })
                store.add_document(doc)
                self._send_json({"document": doc}, HTTPStatus.CREATED)
                return

            if path == "/api/ask":
                self._send_json(agent.answer(data.get("query", ""), int(data.get("top_k", 5))))
                return

            if path == "/api/search":
                self._send_json(agent.search(
                    data.get("query", ""),
                    top_k=int(data.get("top_k", 8)),
                    kinds=data.get("kinds"),
                    tags=data.get("tags"),
                ))
                return

            if path == "/api/survey":
                self._send_json(agent.draft_survey(data.get("topic", ""), int(data.get("top_k", 12))))
                return

            if path == "/api/vision":
                images: list[vision.ImageData] = []
                for item in data.get("images", []):
                    if item.get("image_id"):
                        doc = store.get_document(item["image_id"])
                        if doc is None:
                            raise ValueError(f"影像不存在：{item['image_id']}")
                        images.append(_load_stored_image(doc))
                    elif item.get("data"):
                        images.append(vision.load_image(_decode_data_url(item["data"]), item.get("name", "upload.png")))
                self._send_json(agent.inspect_vision(data.get("query", ""), images))
                return

            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
        except (ValueError, json.JSONDecodeError, KeyError) as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:  # noqa: BLE001
            self._send_json({"error": f"服务异常：{exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)


def main():
    port = int(os.environ.get("PORT", "8000"))
    host = os.environ.get("HOST", "0.0.0.0")
    store.seed_corpus()
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"GeoKB 知识库智能体已启动：http://{host}:{port}")
    print("按 Ctrl+C 停止")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
