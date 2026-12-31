"""文件导入单元测试：Markdown front matter、编码回退与文本型 PDF。"""

import base64
import tempfile
import unittest
import zlib
from pathlib import Path

from app import importer, store


def make_pdf(content: bytes) -> bytes:
    compressed = zlib.compress(content)
    parts = [
        b"%PDF-1.4\n",
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /Contents 4 0 R >>\nendobj\n",
        f"4 0 obj\n<< /Length {len(compressed)} /Filter /FlateDecode >>\nstream\n".encode(),
        compressed,
        b"\nendstream\nendobj\n",
        b"trailer\n<< /Root 1 0 R >>\n%%EOF\n",
    ]
    return b"".join(parts)


def make_pdf_multi(page_streams: list[bytes]) -> bytes:
    """构造多页 PDF：页对象在前，内容流随后，便于校验页码归属。"""
    parts = [
        b"%PDF-1.4\n",
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        f"2 0 obj\n<< /Type /Pages /Kids [3 0 R 5 0 R] /Count {len(page_streams)} >>\nendobj\n".encode(),
    ]
    obj_no = 3
    for i, content in enumerate(page_streams, start=1):
        compressed = zlib.compress(content)
        parts.append(f"{obj_no} 0 obj\n<< /Type /Page /Parent 2 0 R /Contents {obj_no + 1} 0 R >>\nendobj\n".encode())
        parts.append(f"{obj_no + 1} 0 obj\n<< /Length {len(compressed)} /Filter /FlateDecode >>\nstream\n".encode())
        parts.append(compressed)
        parts.append(b"\nendstream\nendobj\n")
        obj_no += 2
    parts.append(b"trailer\n<< /Root 1 0 R >>\n%%EOF\n")
    return b"".join(parts)


class ImporterTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        store.KB_FILE = Path(self.tmp.name) / "kb.json"

    def tearDown(self):
        self.tmp.cleanup()

    def test_front_matter_title_and_tags(self):
        text = "---\ntitle: 昆山 NDVI 实验\ntags: 遥感, NDVI, 昆山\n---\n\n# 正文\n结果良好。\n"
        title, body, tags = importer.extract_text(text.encode("utf-8"), "notes.md")
        self.assertEqual(title, "昆山 NDVI 实验")
        self.assertEqual(tags, ["遥感", "NDVI", "昆山"])
        self.assertIn("结果良好", body)
        self.assertNotIn("title:", body)

    def test_heading_fallback_and_gbk(self):
        text = "# 实验记录\n温度 25 度。\n"
        title, body, _ = importer.extract_text(text.encode("gb18030"), "log.txt")
        self.assertEqual(title, "实验记录")
        self.assertIn("温度 25 度", body)

    def test_pdf_text_extraction(self):
        stream = (
            b"BT\n/F1 12 Tf\n14 TL\n50 700 Td\n"
            b"(Remote Sensing NDVI Review) Tj\nT*\n"
            b"<FEFF9065611F> Tj\nET\n"
        )
        title, body, _ = importer.extract_text(make_pdf(stream), "paper.pdf")
        self.assertEqual(title, "paper")
        self.assertIn("Remote Sensing NDVI Review", body)
        self.assertIn("遥感", body)

    def test_pdf_tj_array(self):
        stream = b"BT\n50 700 Td\n[(Hello ) -250 (World)] TJ\nET\n"
        _, body, _ = importer.extract_text(make_pdf(stream), "a.pdf")
        self.assertIn("Hello World", body)

    def test_pdf_pages_and_chunk_page_numbers(self):
        raw = make_pdf_multi([
            b"BT\n50 700 Td\n(Page one NDVI intro) Tj\nET\n",
            b"BT\n50 700 Td\n(Page two water body) Tj\nET\n",
        ])
        _, body, _ = importer.extract_text(raw, "paper.pdf")
        self.assertIn("\f", body)
        chunks = store.split_into_chunks(body)
        self.assertEqual([c["page"] for c in chunks], [1, 2])
        self.assertTrue(all(c["char_start"] < c["char_end"] for c in chunks))

    def test_text_chunks_have_char_spans_without_page(self):
        doc = importer.import_bytes("第一段讲 NDVI。\n\n第二段讲水体。\n".encode("utf-8"), "notes.md")
        chunks = store.split_into_chunks(doc["content"])
        self.assertEqual(len(chunks), 2)
        for c in chunks:
            self.assertIsNone(c["page"])
            self.assertIn(c["text"].replace("。", "")[:4], doc["content"][c["char_start"]:c["char_end"]])

    def test_unsupported_format_and_size_limit(self):
        with self.assertRaises(ValueError):
            importer.extract_text(b"data", "image.png")
        with self.assertRaises(ValueError):
            importer.decode_upload(base64.b64encode(b"x" * (importer.MAX_FILE_BYTES + 1)).decode())

    def test_import_bytes_into_store(self):
        raw = "---\ntitle: KD-Tree 笔记\ntags: CV\n---\n\n# 原理\n用于影像配准。\n".encode("utf-8")
        doc = importer.import_bytes(raw, "kdtree.md", kind="note", tags=["遥感"])
        self.assertEqual(doc["title"], "KD-Tree 笔记")
        self.assertEqual(doc["tags"], ["CV", "遥感"])
        self.assertEqual(store.get_document(doc["id"])["id"], doc["id"])
        self.assertGreaterEqual(len(store.split_into_chunks(doc["content"])), 1)


if __name__ == "__main__":
    unittest.main()
