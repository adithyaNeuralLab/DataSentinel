"""Tests for universal dataset ingestion, modality detection, and schema inference."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from datasentinel import ColumnRole, Modality, analyze, build_bundle


class _DummyTorchLikeDataset:
    def __init__(self, n: int = 30) -> None:
        rng = np.random.default_rng(7)
        self.x = rng.normal(size=(n, 4))
        self.y = (self.x[:, 0] > 0).astype(int)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int):
        return self.x[idx], int(self.y[idx])


class TestIngestionAndModalities(unittest.TestCase):
    def test_dataframe_and_schema_inference(self) -> None:
        rng = np.random.default_rng(42)
        n = 80
        df = pd.DataFrame(
            {
                "user_id": [f"usr_{i:04d}" for i in range(n)],
                "age": rng.integers(20, 70, size=n),
                "income": rng.normal(50000, 10000, size=n),
                "segment": rng.choice(["A", "B", "C"], size=n),
                "is_active": rng.choice([True, False], size=n),
                "notes": ["This is a realistic multi-word customer feedback sentence number " + str(i) for i in range(n)],
                "const_col": ["same"] * n,
                "target": rng.choice([0, 1], size=n),
            }
        )
        bundle = build_bundle(df, target="target")
        self.assertEqual(bundle.schema["user_id"].role, ColumnRole.IDENTIFIER)
        self.assertEqual(bundle.schema["age"].role, ColumnRole.NUMERIC)
        self.assertEqual(bundle.schema["segment"].role, ColumnRole.CATEGORICAL)
        self.assertEqual(bundle.schema["is_active"].role, ColumnRole.BOOLEAN)
        self.assertEqual(bundle.schema["notes"].role, ColumnRole.TEXT)
        self.assertEqual(bundle.schema["const_col"].role, ColumnRole.CONSTANT)
        self.assertEqual(bundle.modality, Modality.MULTIMODAL)

    def test_file_formats_csv_jsonl_npz(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": ["x", "y", "x", "y"], "y": [0, 1, 0, 1]})

            csv_path = tmp_dir / "data.csv"
            df.to_csv(csv_path, index=False)
            b_csv = build_bundle(csv_path, target="y")
            self.assertEqual(b_csv.n_rows, 4)

            jsonl_path = tmp_dir / "data.jsonl"
            jsonl_path.write_text("\n".join(json.dumps(r) for r in df.to_dict(orient="records")), encoding="utf-8")
            b_jsonl = build_bundle(jsonl_path, target="y")
            self.assertEqual(b_jsonl.n_rows, 4)

            npz_path = tmp_dir / "data.npz"
            np.savez(npz_path, X=np.ones((20, 3)), y=np.arange(20) % 2)
            b_npz = build_bundle(npz_path, target="target")
            self.assertEqual(b_npz.n_rows, 20)
            self.assertIn("target", b_npz.df.columns)

    def test_split_dict_and_xy_tuple_and_torch_like(self) -> None:
        rng = np.random.default_rng(1)
        train_df = pd.DataFrame({"x1": rng.normal(size=50), "y": rng.integers(0, 2, size=50)})
        test_df = pd.DataFrame({"x1": rng.normal(size=40), "y": rng.integers(0, 2, size=40)})
        bundle = build_bundle({"train": train_df, "test": test_df}, target="y")
        self.assertIsNotNone(bundle.reference_df)
        self.assertEqual(len(bundle.reference_df), 50)
        self.assertEqual(bundle.n_rows, 40)

        X = rng.normal(size=(35, 3))
        y = rng.integers(0, 2, size=35)
        b_xy = build_bundle((X, y), target="target")
        self.assertEqual(b_xy.n_rows, 35)
        self.assertEqual(b_xy.n_cols, 4)

        ds = _DummyTorchLikeDataset(30)
        report = analyze(ds, target="target")
        self.assertEqual(report.bundle.n_rows, 30)
        self.assertIn("quality", report.results)

    def test_text_list_and_image_tensor_and_image_dir(self) -> None:
        texts = [f"Natural language corpus sample sentence number {i} with enough tokens." for i in range(40)]
        b_text = build_bundle(texts)
        self.assertEqual(b_text.modality, Modality.TEXT)

        # 4D image tensor batch (N, H, W, C)
        rng = np.random.default_rng(9)
        imgs = rng.integers(0, 255, size=(20, 16, 16, 3), dtype=np.uint8)
        b_img_arr = build_bundle(imgs, modality="image")
        self.assertEqual(b_img_arr.modality, Modality.IMAGE)
        self.assertIn("dhash", b_img_arr.df.columns)

        # Image directory with Pillow
        try:
            from PIL import Image
        except ImportError:
            return

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cats").mkdir()
            (root / "dogs").mkdir()
            for i in range(4):
                arr = rng.integers(0, 255, size=(24, 24, 3), dtype=np.uint8)
                Image.fromarray(arr).save(root / "cats" / f"cat_{i}.png")
                Image.fromarray(arr).save(root / "dogs" / f"dog_{i}.png")
            # Add one corrupt file
            (root / "dogs" / "corrupt.jpg").write_bytes(b"not-an-image")

            rep = analyze(root)
            self.assertEqual(rep.bundle.modality, Modality.IMAGE)
            self.assertEqual(rep.bundle.target_col, "label")
            codes = {iss.code for iss in rep.issues}
            self.assertIn("CORRUPT_IMAGES", codes)
            self.assertIn("IMAGE_EXACT_DUPLICATES", codes)


if __name__ == "__main__":
    unittest.main()
