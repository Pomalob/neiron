"""Распаковка данных курса из NeuroCource.zip в data/raw/<проект>.

Архив содержит три папки с длинными русскими названиями. Скрипт определяет
проект по подстроке в пути и распаковывает файлы в плоскую структуру
(для OCR — сохраняются исходные имена, это разметка).

Пример:
    python tools/extract_data.py
    python tools/extract_data.py --only ocr --force
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.paths import DATA_RAW, ensure  # noqa: E402

DEFAULT_ZIP = Path(r"D:\Claude\проекты\obsidian-vault\Нейронные сети\NeuroCource.zip")

# подстрока в пути архива -> (проект, подпапка внутри data/raw/<проект>)
PROJECT_MARKERS = {
    "маркировки": "ocr",
    "давления": "pressure",
    "номенклатур": "nomenclature",
}

# служебный мусор macOS/Windows/LibreOffice
SKIP_PARTS = {".ipynb_checkpoints", "__MACOSX"}
SKIP_NAMES = {".DS_Store", "Thumbs.db"}


def project_of(name: str) -> str | None:
    for marker, project in PROJECT_MARKERS.items():
        if marker in name:
            return project
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    ap.add_argument("--only", choices=sorted(PROJECT_MARKERS.values()), action="append")
    ap.add_argument("--force", action="store_true", help="перезаписать существующие файлы")
    args = ap.parse_args()

    if not args.zip.exists():
        print(f"Архив не найден: {args.zip}")
        return 2

    ensure(DATA_RAW)
    wanted = set(args.only) if args.only else set(PROJECT_MARKERS.values())

    with zipfile.ZipFile(args.zip) as z:
        info = z.infolist()
        targets = []
        for item in info:
            if item.is_dir():
                continue
            name = item.filename
            parts = set(name.split("/"))
            if parts & SKIP_PARTS or Path(name).name in SKIP_NAMES:
                continue
            if "__MACOSX" in name:
                continue
            project = project_of(name)
            if project is None or project not in wanted:
                continue
            targets.append((item, project, Path(name).name))

        total = sum(i.file_size for i, _, _ in targets)
        print(f"Файлов к распаковке: {len(targets)}, объём {total / 2**20:.0f} МБ")

        done_bytes = 0
        for n, (item, project, filename) in enumerate(targets, 1):
            out_dir = DATA_RAW / project
            out_dir.mkdir(parents=True, exist_ok=True)
            out = out_dir / filename
            if out.exists() and not args.force:
                done_bytes += item.file_size
                continue
            with z.open(item) as src, out.open("wb") as dst:
                while chunk := src.read(1 << 20):
                    dst.write(chunk)
            done_bytes += item.file_size
            if n % 200 == 0 or n == len(targets):
                print(f"  {n}/{len(targets)}  ({done_bytes / 2**20:.0f} МБ)", flush=True)

    for project in sorted(wanted):
        p = DATA_RAW / project
        cnt = sum(1 for _ in p.rglob("*") if _.is_file())
        print(f"{project}: {cnt} файлов в {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
