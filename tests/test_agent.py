"""GeoKB 核心单元测试：分块、混合检索、引用溯源、综述与 CV 算子。"""

import base64
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from app import agent, store, vision
from app.retrieval import HybridIndex, tokenize


class GeoKBTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        store.KB_FILE = root / "kb.json"
        store.IMAGES_DIR = root / "images"
        agent.LOG_FILE = root / "logs.json"
        store.seed_corpus()

    def tearDown(self):
        self.tmp.cleanup()

    def test_chunking_keeps_section_and_paragraph(self):
        text = "# 实验目的\n验证 NDVI 计算。\n\n# 实验结果\n植被指数升高。\n"
        chunks = store.split_into_chunks(text)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0]["section"], "实验目的")
        self.assertEqual(chunks[1]["section"], "实验结果")
        self.assertEqual(chunks[1]["paragraph"], 2)

    def test_tokenize_mixed_language(self):
        tokens = tokenize("NDVI 植被指数 2026")
        self.assertIn("ndvi", tokens)
        self.assertIn("植被", tokens)
        self.assertIn("被指", tokens)
        self.assertIn("2026", tokens)

    def test_hybrid_search_ranks_relevant_first(self):
        chunks = store.load_chunks()
        idx = HybridIndex(chunks)
        hits = idx.search("NDVI 植被指数如何计算", top_k=3)
        self.assertTrue(hits)
        self.assertIn("NDVI", hits[0]["title"])
        self.assertGreater(hits[0]["bm25"], 0)

    def test_answer_has_citations_and_abstains_without_evidence(self):
        r = agent.answer("NDVI 的波段公式是什么？")
        self.assertEqual(r["mode"], "extractive")
        self.assertTrue(r["citations"])
        self.assertIn("[1]", r["answer"])
        for c in r["citations"]:
            self.assertTrue(store.get_document(c["doc_id"]))

        empty = agent.answer("量子纠缠在火星尘暴中的应用")
        self.assertEqual(empty["mode"], "abstain")
        self.assertEqual(empty["citations"], [])

    def test_survey_draft_has_sections_and_citations(self):
        r = agent.draft_survey("遥感变化检测")
        self.assertIn("研究背景与意义", r["markdown"])
        self.assertIn("主要方法与技术路线", r["markdown"])
        self.assertIn("参考文献与证据来源", r["markdown"])
        self.assertIn("[1]", r["markdown"])
        self.assertTrue(r["citations"])

    def test_png_roundtrip(self):
        arr = np.array([[[10, 120, 240], [30, 60, 90]], [[200, 10, 20], [0, 255, 0]]], dtype=np.uint8)
        url = vision.encode_png(arr)
        raw = base64.b64decode(url.split(",", 1)[1])
        img = vision.load_image(raw, "test.png")
        self.assertEqual((img.height, img.width, img.bands), (2, 2, 3))
        np.testing.assert_array_equal(img.array, arr)

    def test_basic_stats_and_edges(self):
        arr = np.zeros((32, 32), dtype=np.uint8)
        arr[:, 16:] = 220
        img = vision.ImageData(arr, "synthetic.png", 1)
        stats = vision.basic_stats(img)
        self.assertEqual(stats["image"]["width"], 32)
        self.assertGreater(stats["std"], 50)
        self.assertTrue(stats["preview"].startswith("data:image/png;base64,"))
        edges = vision.edge_analysis(img)
        self.assertGreater(edges["edge_ratio"], 0)

    def test_ndvi_and_change_detection(self):
        nir = np.full((20, 20), 180, dtype=np.uint8)
        red = np.full((20, 20), 40, dtype=np.uint8)
        result = vision.ndvi_analysis(vision.ImageData(nir, "nir", 1), vision.ImageData(red, "red", 1))
        self.assertAlmostEqual(result["mean"], 0.6364, places=3)
        self.assertGreater(result["class_ratio"]["vegetation"], 0.9)

        after = nir.copy()
        after[:10, :10] = 20
        change = vision.change_detection(vision.ImageData(nir, "t1", 1), vision.ImageData(after, "t2", 1))
        self.assertGreater(change["changed_ratio"], 0.1)
        self.assertTrue(change["regions"])

    def test_route_vision_intents(self):
        arr = np.full((16, 16), 120, dtype=np.uint8)
        img = vision.ImageData(arr, "a.png", 1)
        self.assertEqual(vision.route_vision("尺寸和亮度", [img])["tool"], "vision.basic_stats")
        self.assertEqual(vision.route_vision("Sobel 边缘", [img])["tool"], "vision.edges")
        self.assertEqual(vision.route_vision("高亮目标连通域", [img])["tool"], "vision.blobs")
        self.assertEqual(
            vision.route_vision("计算 NDVI", [img, vision.ImageData(arr, "b.png", 1)])["tool"],
            "vision.ndvi",
        )

    def test_document_add_delete(self):
        doc = store.make_document("测试实验", "# 目的\n测试分块与检索。", kind="experiment", tags=["测试"])
        store.add_document(doc)
        self.assertIsNotNone(store.get_document(doc["id"]))
        self.assertTrue(store.delete_document(doc["id"]))
        self.assertIsNone(store.get_document(doc["id"]))


if __name__ == "__main__":
    unittest.main()
