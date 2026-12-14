"""Download one model's training archive or individual evaluation graphs."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

REPO = "rmanluo/GFM-RAG-Data"
ARCHIVES = {
    "gfm-rag": "gfm_rag_train.zip",
    "g-reasoner": "g_reasoner_train_release.zip",
}
BENCHMARKS = {"hotpotqa": 91, "musique": 20, "2wikimultihopqa": 168}


def dataset_files(split: str) -> tuple[str, ...]:
    return (
        "raw/documents.json",
        f"raw/{split}.json",
        f"processed/stage1/{split}.json",
        "processed/stage1/nodes.csv",
        "processed/stage1/relations.csv",
        "processed/stage1/edges.csv",
    )


def select_files(model: str, split: str, dataset: str | None) -> list[str]:
    files = []
    if split in ("train", "all"):
        if dataset:
            raise ValueError(
                "--dataset requires --split test. Training uses one ZIP per model."
            )
        files.append(f"{model}/train/{ARCHIVES[model]}")
    if split in ("test", "all"):
        for name in (dataset,) if dataset else BENCHMARKS:
            folder = f"{name}_test"
            if model == "g-reasoner" and name == "hotpotqa":
                folder += "_v2"
            prefix = f"{model}/test/{folder}"
            files.extend(f"{prefix}/{part}" for part in dataset_files("test"))
    return files


def extract_training(archive: Path, destination: Path) -> None:
    with ZipFile(archive) as data:
        required = {
            Path(f"{name}_train{i}", filename)
            for name, count in BENCHMARKS.items()
            for i in range(count)
            for filename in dataset_files("train")
        }
        found = set()
        for item in data.infolist():
            path = Path(item.filename)
            if path.is_absolute() or ".." in path.parts or "\\" in item.filename:
                raise ValueError(f"Unsafe ZIP member {item.filename!r}")
            if item.is_dir():
                continue
            for index in range(len(path.parts)):
                relative = Path(*path.parts[index:])
                if relative not in required:
                    continue
                target = destination / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                with data.open(item) as src, target.open("xb") as out:
                    shutil.copyfileobj(src, out)
                found.add(relative)
                break
        if missing := required - found:
            raise ValueError(
                f"Missing {len(missing)} training files, including {min(missing)}"
            )


def install(source: Path, root: Path) -> None:
    folders = sorted(p for p in source.iterdir() if p.is_dir())
    if not folders:
        raise ValueError(f"No datasets found in {source}")
    for folder in folders:
        target = root / folder.name
        if target.exists() or target.is_symlink():
            raise FileExistsError(
                f"{target} already exists. Choose another --output-dir."
            )
    for folder in folders:
        folder.rename(root / folder.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=ARCHIVES)
    parser.add_argument("--split", required=True, choices=("train", "test", "all"))
    parser.add_argument("--dataset", choices=BENCHMARKS, help="Single test benchmark")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data"),
        help="Parent directory for model-specific data",
    )
    parser.add_argument("--revision", default="main", help="HF branch, tag or commit")
    args = parser.parse_args()
    files = select_files(args.model, args.split, args.dataset)
    root = args.output_dir / args.model
    root.mkdir(parents=True, exist_ok=True)
    if args.split != "train":
        for name in files:
            if "/test/" in name and (root / Path(name).parts[2]).exists():
                raise FileExistsError(
                    f"Test data already exists in {root}. Choose another --output-dir."
                )
    with TemporaryDirectory(dir=root) as tmp:
        subprocess.run(
            [
                "hf",
                "download",
                REPO,
                *files,
                "--repo-type",
                "dataset",
                "--revision",
                args.revision,
                "--local-dir",
                tmp,
            ],
            check=True,
        )
        for name in files:
            if not (Path(tmp) / name).stat().st_size:
                raise ValueError(f"Empty download {name}")
        staged = Path(tmp) / args.model / "test"
        if args.split in ("train", "all"):
            extract_training(Path(tmp) / files[0], staged)
        install(staged, root)
    print(f"Data root {root}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, BadZipFile, subprocess.CalledProcessError) as exc:
        sys.exit(f"Download failed. {exc}")
