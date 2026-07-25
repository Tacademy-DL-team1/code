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
            blocks,
            "Jupyter Notebook",
            "테스트",
            "https://notion.so/page",
            ["홍길동"],
        )
        notebook = json.loads(content)
        code_cell = next(
            cell for cell in notebook["cells"] if cell["cell_type"] == "code"
        )
        self.assertEqual(code_cell["outputs"], [])
        self.assertIsNone(code_cell["execution_count"])
        self.assertNotIn("weights.pth", content)
        self.assertIn("원작성자: 홍길동", content)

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
            ["조은나라"],
        )
        self.assertIn("원작성자: 조은나라", summary)
        self.assertIn("RF-DETR", summary)
        self.assertIn("OpenCV", summary)
        self.assertIn("PyTorch", summary)
        self.assertIn("infer", summary)

    def test_reads_original_authors_from_people_property(self):
        properties = {
            "사람": {
                "type": "people",
                "people": [
                    {"id": "person-1", "name": "조은나라"},
                    {"id": "person-2", "name": "이용현"},
                ],
            }
        }
        self.assertEqual(
            sync.property_people_names(properties),
            ["조은나라", "이용현"],
        )

    def test_formats_existing_code_title_convention(self):
        number = sync.code_number_from_target(
            "notebooks/pipelines/15_final-pipeline.ipynb",
            fallback=99,
        )
        self.assertEqual(number, 15)
        self.assertEqual(
            sync.github_item_title(number, "최종 코드 갱신"),
            "[Code 15] 최종 코드 갱신 코드 등록",
        )

    def test_uses_next_sequence_when_filename_has_no_number(self):
        self.assertEqual(
            sync.code_number_from_target("src/pipelines/custom.py", fallback=16),
            16,
        )

    def test_generated_summary_can_be_written_back_to_notion(self):
        class RecordingApi:
            def __init__(self):
                self.calls = []

            def request(self, method, path, payload=None):
                self.calls.append((method, path, payload))
                return {}

        client = sync.NotionClient.__new__(sync.NotionClient)
        client.api = RecordingApi()
        client.update_page(
            "page-id",
            status="처리 중",
            summary="자동 생성된 변경 요약",
        )

        method, path, payload = client.api.calls[0]
        self.assertEqual(method, "PATCH")
        self.assertEqual(path, "/pages/page-id")
        self.assertEqual(
            payload["properties"]["변경 요약"]["rich_text"][0]["text"]["content"],
            "자동 생성된 변경 요약",
        )


if __name__ == "__main__":
    unittest.main()
