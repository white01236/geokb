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

    def test_import_dedup_by_content_fingerprint(self):
        """同内容重复导入不新增文档，返回已有文档并带 duplicate 标记。"""
        raw = "---\ntitle: 去重测试\n---\n\n# 内容\n同一段正文。\n".encode("utf-8")
        first = importer.import_bytes(raw, "a.md", kind="note")
        self.assertFalse(first.get("duplicate", False))
        total_after_first = len(store.load_documents())
        again = importer.import_bytes(raw, "b.md", kind="paper")
        self.assertTrue(again.get("duplicate"))
        self.assertEqual(again["id"], first["id"])
        self.assertEqual(len(store.load_documents()), total_after_first)
        # 内容相同但标题不同的文件同样命中指纹
        raw2 = "---\ntitle: 另一个标题\n---\n\n# 内容\n同一段正文。\n".encode("utf-8")
        third = importer.import_bytes(raw2, "c.md", kind="note")
        self.assertTrue(third.get("duplicate"))
        # 内容不同则正常入库
        raw3 = "---\ntitle: 去重测试\n---\n\n# 内容\n不一样的正文。\n".encode("utf-8")
        fourth = importer.import_bytes(raw3, "d.md", kind="note")
        self.assertFalse(fourth.get("duplicate", False))
        self.assertEqual(len(store.load_documents()), total_after_first + 1)

    def test_pdf_uppercase_extension_and_multi_page_spans(self):
        """回归：大写后缀可识别；三页 PDF 的页码与字符偏移逐块对齐。"""
        raw = make_pdf_multi([
            b"BT\n50 700 Td\n(NIR band reflectance) Tj\nET\n",
            b"BT\n50 700 Td\n(Red band calibration) Tj\nET\n",
            b"BT\n50 700 Td\n(NDVI result summary) Tj\nET\n",
        ])
        title, body, _ = importer.extract_text(raw, "REPORT.PDF")
        self.assertEqual(title, "REPORT")
        chunks = store.split_into_chunks(body)
        self.assertEqual([c["page"] for c in chunks], [1, 2, 3])
        for c in chunks:
            self.assertGreaterEqual(c["char_start"], 0)
            self.assertLessEqual(c["char_end"], len(body))
            self.assertIn(c["text"].strip()[:6], body)

    def test_pdf_page_text_not_cross_assigned(self):
        """回归：第 1 页内容不得串到第 2 页分块。"""
        raw = make_pdf_multi([
            b"BT\n50 700 Td\n(water body extraction) Tj\nET\n",
            b"BT\n50 700 Td\n(urban expansion analysis) Tj\nET\n",
        ])
        _, body, _ = importer.extract_text(raw, "a.pdf")
        chunks = store.split_into_chunks(body)
        page1_chunks = [c for c in chunks if c["page"] == 1]
        page2_chunks = [c for c in chunks if c["page"] == 2]
        self.assertTrue(page1_chunks and page2_chunks)
        self.assertTrue(all("urban" not in c["text"] for c in page1_chunks))
        self.assertTrue(all("water" not in c["text"] for c in page2_chunks))

    def test_exact_size_limit_allowed(self):
        """回归：恰好等于上限的文件应放行，仅超限才拒绝。"""
        data = b"a" * importer.MAX_FILE_BYTES
        title, _, _ = importer.extract_text(data, "big.txt")
        self.assertTrue(title)

    def test_long_text_chunk_overlap_keeps_coverage(self):
        """回归：长文本分块（带 overlap）合并后应覆盖原文全部句子。"""
        text = "".join(f"第{i}段讲述影像处理流程的细节内容。" for i in range(30))
        chunks = store.split_into_chunks(text)
        self.assertGreater(len(chunks), 1)
        joined = "".join(c["text"] for c in chunks)
        for i in (0, 10, 29):
            self.assertIn(f"第{i}段", joined)
        self.assertTrue(all(c["char_end"] > c["char_start"] for c in chunks))


if __name__ == "__main__":
    unittest.main()
