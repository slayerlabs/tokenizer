"""Small real training tests: no full-corpus training or external dependencies."""

import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_ab import check_saved_artifacts, run_training
from working import load_tokenizer, train_bpe


class TrainingWorkflowTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "data").mkdir()
        self.texts = {
            "A": ("Polska literatura i wiadomości. Zażółć gęślą jaźń. " * 20),
            "B": ("Ethereum blockchain i DeFi. Polski tokenizer NFT. " * 20),
        }
        config = {"base_vocab_size": 256, "vocab_sizes": [260, 270],
                  "variants": {v: f"data/train_{v}.txt" for v in self.texts},
                  "ab_manifest": "data/ab_manifest.json", "artifacts_folder": "artifacts", "results_folder": "results"}
        (self.root / "experiment_config.json").write_text(json.dumps(config))
        manifest = {"variants": {}}
        for variant, text in self.texts.items():
            raw = text.encode()
            (self.root / config["variants"][variant]).write_bytes(raw)
            manifest["variants"][variant] = {"sha256": hashlib.sha256(raw).hexdigest()}
        (self.root / "data/ab_manifest.json").write_text(json.dumps(manifest))
        shutil.copyfile(Path(__file__).resolve().parents[1] / "working.py", self.root / "working.py")

    def snapshot(self):
        return {str(p.relative_to(self.root)): p.read_bytes() for p in (self.root / "artifacts").rglob("*.json")}

    def test_training_matches_reference_and_reuse_preserves_artifacts(self):
        first = run_training(self.root)
        self.assertTrue(all(row["action"] == "trained" for row in first))
        for variant, text in self.texts.items():
            expected = train_bpe(text, 270)
            for size in (260, 270):
                actual, _ = load_tokenizer(self.root / f"artifacts/{variant}_{size}")
                self.assertEqual(list(actual.items()), list(expected.items())[:size - 256])
        snapshot = self.snapshot()
        again = run_training(self.root)
        self.assertTrue(all(row["action"] == "reused" and row["training_seconds"] is None for row in again))
        self.assertEqual(snapshot, self.snapshot())
        forced = run_training(self.root, force=True)
        self.assertTrue(all(row["action"] == "trained" for row in forced))
        self.assertEqual(snapshot, self.snapshot())

    def test_missing_prefix_restored_without_retraining(self):
        run_training(self.root)
        largest = (self.root / "artifacts/A_270/merges.json").read_bytes()
        shutil.rmtree(self.root / "artifacts/A_260")
        rows = run_training(self.root, variants=["A"])
        self.assertEqual(rows[0]["action"], "reused")
        self.assertEqual(rows[0]["restored_prefix_sizes"], [260])
        self.assertEqual(largest, (self.root / "artifacts/A_270/merges.json").read_bytes())

    def test_bad_input_rejected_before_any_artifact_write(self):
        (self.root / "data/train_B.txt").write_text("changed")
        with self.assertRaisesRegex(ValueError, "Suma kontrolna"):
            run_training(self.root)
        self.assertFalse((self.root / "artifacts").exists())

    def test_updated_manifest_does_not_allow_reusing_old_tokenizers(self):
        run_training(self.root)
        snapshot = self.snapshot()
        raw = b"Different training data with a freshly updated manifest."
        (self.root / "data/train_A.txt").write_bytes(raw)
        path = self.root / "data/ab_manifest.json"
        manifest = json.loads(path.read_text())
        manifest["variants"]["A"]["sha256"] = hashlib.sha256(raw).hexdigest()
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "nie odpowiadają"):
            run_training(self.root)
        self.assertEqual(snapshot, self.snapshot())

    def test_artifact_check_works_without_corpora_and_keeps_files_unchanged(self):
        run_training(self.root)
        for variant in self.texts:
            (self.root / f"data/train_{variant}.txt").unlink()
        before = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        labels = check_saved_artifacts(self.root)
        self.assertEqual(labels, ["A_260", "A_270", "B_260", "B_270"])
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()})

    def test_check_only_is_read_only_and_rejects_bad_vocabulary(self):
        run_training(self.root)
        before = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        run_training(self.root, check_only=True)
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()})
        path = self.root / "artifacts/A_260/vocab.json"
        vocab = json.loads(path.read_text())
        vocab["0"] = "01"
        path.write_text(json.dumps(vocab))
        with self.assertRaises(ValueError):
            run_training(self.root, check_only=True)


if __name__ == "__main__":
    unittest.main()
