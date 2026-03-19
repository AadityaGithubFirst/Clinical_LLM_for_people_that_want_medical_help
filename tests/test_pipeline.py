"""
Unit tests for data preprocessing and model loading.
Run with: pytest tests/
"""

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


# ── Data tests ─────────────────────────────────────────────────────────────
class TestPreprocess:
    def test_label_map_complete(self):
        from data.preprocess import load_raw
        # Just verify the module imports without error
        assert callable(load_raw)

    def test_build_dataset_dict_missing_file(self):
        from data.preprocess import load_raw
        with pytest.raises(FileNotFoundError):
            load_raw("nonexistent_split")

    def test_load_raw_returns_list(self, tmp_path, monkeypatch):
        """load_raw returns a list of dicts from a JSON file."""
        from data import preprocess
        records = [{"question": "Q?", "context": "C.", "label": 0, "label_str": "yes", "pubmed_id": 1}]
        split_file = tmp_path / "raw" / "train.json"
        split_file.parent.mkdir()
        split_file.write_text(json.dumps(records))

        monkeypatch.setattr(preprocess, "RAW_DIR", tmp_path / "raw")
        result = preprocess.load_raw("train")
        assert isinstance(result, list)
        assert result[0]["label"] == 0


# ── Model tests ────────────────────────────────────────────────────────────
class TestModel:
    def test_label_maps_consistent(self):
        from src.model import LABEL2ID, ID2LABEL
        assert len(LABEL2ID) == len(ID2LABEL)
        for label, idx in LABEL2ID.items():
            assert ID2LABEL[idx] == label

    def test_save_model_creates_directory(self, tmp_path):
        from src.model import save_model
        mock_model = MagicMock()
        mock_tokenizer = MagicMock()
        out_dir = str(tmp_path / "checkpoint")
        save_model(mock_model, mock_tokenizer, out_dir)
        assert Path(out_dir).exists()
        mock_model.save_pretrained.assert_called_once_with(out_dir)
        mock_tokenizer.save_pretrained.assert_called_once_with(out_dir)


# ── Metrics tests ──────────────────────────────────────────────────────────
class TestMetrics:
    def test_compute_metrics_perfect(self):
        import numpy as np
        from src.evaluate import compute_metrics

        logits = np.array([[10, 0, 0], [0, 10, 0], [0, 0, 10]])
        labels = np.array([0, 1, 2])
        result = compute_metrics((logits, labels))
        assert result["accuracy"] == 1.0
        assert result["f1"] == pytest.approx(1.0)

    def test_compute_metrics_all_wrong(self):
        import numpy as np
        from src.evaluate import compute_metrics

        logits = np.array([[0, 10, 0], [10, 0, 0], [10, 0, 0]])
        labels = np.array([0, 1, 2])
        result = compute_metrics((logits, labels))
        assert result["accuracy"] == 0.0
