import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from scripts.download_data import extract_training, select_files


class DownloadTest(unittest.TestCase):
    def test_hotpot_test_excludes_training_and_other_models(self) -> None:
        files = select_files("g-reasoner", "test", "hotpotqa")
        self.assertEqual(len(files), 6)
        self.assertTrue(
            all(f.startswith("g-reasoner/test/hotpotqa_test_v2/") for f in files)
        )

    def test_train_only_skips_test_and_legacy(self) -> None:
        self.assertEqual(
            select_files("gfm-rag", "train", None), ["gfm-rag/train/gfm_rag_train.zip"]
        )

    def test_unsafe_archive_cannot_write_outside_destination(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            archive = base / "bad.zip"
            with ZipFile(archive, "w") as z:
                z.writestr("../escape", "unexpected")
            with self.assertRaises(ValueError):
                extract_training(archive, base / "data")
            self.assertFalse((base / "escape").exists())

    def test_wrapped_archive_installs_all_training_shards_without_test_data(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            archive = base / "train.zip"
            with ZipFile(archive, "w") as z:
                for name, count in (
                    ("hotpotqa", 91),
                    ("musique", 20),
                    ("2wikimultihopqa", 168),
                ):
                    for i in range(count):
                        for filename in (
                            "raw/documents.json",
                            "raw/train.json",
                            "processed/stage1/train.json",
                            "processed/stage1/edges.csv",
                            "processed/stage1/nodes.csv",
                            "processed/stage1/relations.csv",
                        ):
                            z.writestr(f"wrapper/{name}_train{i}/{filename}", "[]")
                z.writestr("wrapper/musique_test/raw/test.json", "[]")
            extract_training(archive, base / "data")
            self.assertEqual(len(list((base / "data").iterdir())), 279)
            self.assertEqual(
                (base / "data/2wikimultihopqa_train167/raw/train.json").read_text(),
                "[]",
            )
