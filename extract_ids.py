"""
Extract @username-style IDs from a folder, ZIP, or single image using OCR.
Saves results to a CSV/XLSX file.

Usage:
    python3 extract_ids.py /path/to/input output.xlsx
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from ocr_core import build_rows_from_entries, iter_image_entries_from_path
from xlsx_export import rows_to_xlsx_bytes


def write_csv(rows: list[dict], output_path: str | Path) -> None:
    headers = ["Filename", "Best ID", "ID(s) Found"]
    with open(output_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in headers})


def write_output(rows: list[dict], output_path: str | Path) -> None:
    output_path = Path(output_path)
    if output_path.suffix.lower() == ".csv":
        write_csv(rows, output_path)
        return

    try:
        data = rows_to_xlsx_bytes(rows)
        output_path.write_bytes(data)
    except Exception as exc:
        fallback = output_path.with_suffix(".csv")
        write_csv(rows, fallback)
        print(f"XLSX export failed ({exc}); wrote CSV fallback to {fallback}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract @ids from images, folders, or ZIP files.")
    parser.add_argument("input", help="Input folder, ZIP file, or single image")
    parser.add_argument("output", help="Output .xlsx or .csv file")
    parser.add_argument(
        "--no-recursive",
        action="store_true",
        help="Do not search subfolders when the input is a directory",
    )
    args = parser.parse_args()

    source = Path(args.input)
    output_path = Path(args.output)

    if not source.exists():
        raise SystemExit(f"Error: '{source}' does not exist")

    entries = list(iter_image_entries_from_path(source, recursive=not args.no_recursive))
    print(f"Found {len(entries)} image(s) to process...")

    rows = build_rows_from_entries(entries)

    for i, row in enumerate(rows, 1):
        best = row.get("Best ID") or "NO ID FOUND"
        print(f"  [{i}/{len(rows)}] {row.get('Filename', '')}: {best}")

    write_output(rows, output_path)
    print(f"\nDone. Saved results to {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
