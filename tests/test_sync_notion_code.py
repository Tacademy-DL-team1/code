import importlib.util
import json
import sys
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).parents[1] / "scripts" / "sync_notion_code.py"
SPEC = importlib.util.spec_from_file_location("sync_notion_code", MODULE_PATH)
sync = importlib.util.module_from_spec(SPEC)
assert SPEC.loader
sys.modules[SPEC.name] = sync
SPEC.loader.exec_module(sync)


class SyncNotionCodeTests(unittest.TestCase):
    def test_infers_paths_from_repository_categories(self):
        self.assertEqual(
            sync.infer_target_path(
                "YOLO13 학습", "12345678-aaaa-bbbb-cccc-123456789012",
                "Jupyter Notebook", 15
            ),
            "notebooks/detection/15_yolo13.ipynb",
        )
        self.assertEqual(
            sync.infer_target_path(
                "GPU 처리속도 측정", "12345678-aaaa-bbbb-cccc-123456789012",
                "Python", 16
            ),
            "src/benchmarks/16_speed-benchmark.py",
        )

    def test_rejects_unsafe_paths(self):
        with self.assertRaises(sync.SyncError):
            sync.validate_target_path("../secret.py", "Python")
        with self.assertRaises(sync.SyncError):
            sync.validate_target_path("models/model.pth", "Python")
        with self.assertRaises(sync.SyncError):
            sync.validate_target_path("src/pipeline.ipynb", "Jupyter Notebook")

    def test_detects_real_tokens_but_allows_placeholders(self):
        self.assertIsNotNone(sync.find_secret("API_KEY='abcdefghijklmnopqrstuvwxyz1234'"))
        self.assertIsNone(sync.find_secret("API_KEY='your-api-key'"))

    def test_notebook_export_removes_execution_state(self):
        blocks = [
            {
                "type": "paragraph",
                "paragraph": {"rich_text": [{"plain_text": "설명"}]},
            },
            {
                "type": "code",
                "code": {
                    "language": "python",
                    "rich_text": [{"plain_text": "print('ok')"}],
                },
            },
            {"type": "file", "file": {"name": "weights.pth"}},
        ]
        content = sync.export_code(
            blocks, "Jupyter Notebook", "테스트", "https://notion.so/page"
        )
        notebook = json.loads(content)
        code_cell = next(
            cell for cell in notebook["cells"] if cell["cell_type"] == "code"
        )
        self.assertEqual(code_cell["outputs"], [])
        self.assertIsNone(code_cell["execution_count"])
        self.assertNotIn("weights.pth", content)

    def test_python_export_rejects_colab_magic_during_validation(self):
        blocks = [{
            "type": "code",
            "code": {
                "language": "python",
                "rich_text": [{"plain_text": "!pip install example"}],
            },
        }]
        content = sync.export_code(
            blocks, "Python", "테스트", "https://notion.so/page"
        )
        with self.assertRaises(sync.SyncError):
            sync.validate_content(content, "Python", "src/pipelines/15_test.py")

    def test_automatic_summary_uses_code_signals(self):
        content = "import cv2\nimport torch\nfrom rfdetr import RFDETRBase\n\ndef infer():\n    pass\n"
        summary = sync.automatic_summary(
            "RF-DETR 영상 추론",
            "Python",
            "src/pipelines/15_inference.py",
            content,
        )
        self.assertIn("RF-DETR", summary)
        self.assertIn("OpenCV", summary)
        self.assertIn("PyTorch", summary)
        self.assertIn("infer", summary)


if __name__ == "__main__":
    unittest.main()
