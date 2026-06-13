from __future__ import annotations

import csv
import io
import re
import subprocess
import zipfile
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageEnhance, ImageFilter, ImageOps


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}
HANDLE_RE = re.compile(r"@[A-Za-z0-9._-]{2,24}")


@dataclass
class OCRMatch:
    text: str
    score: float = 0.0
    hits: int = 0
    max_conf: float | None = None
    sources: list[str] = field(default_factory=list)

    def as_row(self) -> dict:
        return {
            "text": self.text,
            "score": round(self.score, 2),
            "hits": self.hits,
            "max_conf": None if self.max_conf is None else round(self.max_conf, 1),
            "sources": " | ".join(self.sources[:5]),
        }


def normalize_ocr_text(text: str) -> str:
    if not text:
        return ""

    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00b4": "'",
        "＠": "@",
        "\u200b": "",
        "\ufeff": "",
        "|": "l",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)

    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def compact_ocr_text(text: str) -> str:
    return re.sub(r"\s+", "", normalize_ocr_text(text))


def _safe_crop(img: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    w, h = img.size
    left, top, right, bottom = box
    left = max(0, min(w, left))
    top = max(0, min(h, top))
    right = max(left + 1, min(w, right))
    bottom = max(top + 1, min(h, bottom))
    return img.crop((left, top, right, bottom))


def generate_ocr_variants(img: Image.Image) -> list[tuple[str, Image.Image]]:
    rgb = img.convert("RGB")
    gray = rgb.convert("L")

    w, h = gray.size
    crops = [
        ("full", gray),
        ("top-half", _safe_crop(gray, (0, 0, w, int(h * 0.55)))),
        ("top-left", _safe_crop(gray, (0, 0, int(w * 0.9), int(h * 0.45)))),
    ]

    variants: list[tuple[str, Image.Image]] = []
    for crop_name, crop in crops:
        resized_2x = crop.resize(
            (min(6000, max(1, crop.width * 2)), min(6000, max(1, crop.height * 2))),
            resample=Image.Resampling.LANCZOS,
        )
        variants.extend(
            [
                (f"{crop_name}-gray", crop),
                (f"{crop_name}-up2", resized_2x),
                (f"{crop_name}-autocontrast", ImageOps.autocontrast(crop)),
                (f"{crop_name}-contrast", ImageEnhance.Contrast(crop).enhance(1.8)),
                (
                    f"{crop_name}-binary",
                    crop.point(lambda x: 0 if x < 160 else 255, mode="1").convert("L"),
                ),
            ]
        )

    return variants


def _ocr_text(img: Image.Image, config: str) -> str:
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        img.save(tmp.name)
        tmp_path = tmp.name

    try:
        cmd = ["tesseract", tmp_path, "stdout"]
        if config:
            cmd.extend(config.split())
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        return proc.stdout
    finally:
        try:
            Path(tmp_path).unlink(missing_ok=True)
        except Exception:
            pass


def _ocr_data_rows(img: Image.Image, config: str) -> list[dict]:
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        img.save(tmp.name)
        tmp_path = tmp.name

    try:
        cmd = ["tesseract", tmp_path, "stdout"]
        if config:
            cmd.extend(config.split())
        cmd.append("tsv")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        raw = proc.stdout
    finally:
        try:
            Path(tmp_path).unlink(missing_ok=True)
        except Exception:
            pass

    if not raw.strip():
        return []

    reader = csv.DictReader(io.StringIO(raw), delimiter="\t")
    rows = []
    for row in reader:
        text = (row.get("text") or "").strip()
        if not text:
            continue
        try:
            conf = float(row.get("conf", "-1") or -1)
        except Exception:
            conf = -1.0
        rows.append(
            {
                "text": text,
                "conf": conf,
                "block_num": int(row.get("block_num", 0) or 0),
                "par_num": int(row.get("par_num", 0) or 0),
                "line_num": int(row.get("line_num", 0) or 0),
                "left": int(row.get("left", 0) or 0),
                "top": int(row.get("top", 0) or 0),
                "width": int(row.get("width", 0) or 0),
                "height": int(row.get("height", 0) or 0),
            }
        )
    return rows


def _group_lines(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[int, int, int], list[dict]] = {}
    for row in rows:
        key = (row["block_num"], row["par_num"], row["line_num"])
        groups.setdefault(key, []).append(row)

    lines = []
    for key, items in groups.items():
        items = sorted(items, key=lambda r: r.get("left", 0))
        texts = [normalize_ocr_text(r["text"]) for r in items if r.get("text")]
        line_text = " ".join(texts).strip()
        if not line_text:
            continue
        x1 = min(r["left"] for r in items)
        y1 = min(r["top"] for r in items)
        x2 = max(r["left"] + r["width"] for r in items)
        y2 = max(r["top"] + r["height"] for r in items)
        confs = [r["conf"] for r in items if r.get("conf", -1) >= 0]
        lines.append(
            {
                "key": key,
                "text": line_text,
                "compact": compact_ocr_text(line_text),
                "bbox": (x1, y1, x2 - x1, y2 - y1),
                "avg_conf": sum(confs) / len(confs) if confs else None,
            }
        )
    return lines


def _add_candidate(bucket: dict[str, OCRMatch], text: str, score: float, conf: float | None, source: str) -> None:
    if not text:
        return
    text = text.strip()
    if not text.startswith("@"):
        text = "@" + text.lstrip("@")
    if len(text) < 3:
        return

    if source.startswith("top-left"):
        score += 1.5
    elif source.startswith("top-half"):
        score += 1.0
    elif source.startswith("full"):
        score += 0.25

    key = text.lower()
    item = bucket.get(key)
    if item is None:
        item = OCRMatch(text=text)
        bucket[key] = item

    item.hits += 1
    item.score += score
    if conf is not None and conf >= 0:
        item.max_conf = conf if item.max_conf is None else max(item.max_conf, conf)
        item.score += max(0.0, conf) / 10.0
    if source not in item.sources:
        item.sources.append(source)


def _extract_handles_from_text(text: str) -> list[str]:
    lines = [normalize_ocr_text(line) for line in text.splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        return []

    compact_lines = [compact_ocr_text(line) for line in lines]
    search_indices: set[int] = set()

    for idx, line in enumerate(compact_lines):
        lowered = line.lower()
        if "onedash" in lowered:
            for offset in range(0, 3):
                if idx + offset < len(compact_lines):
                    search_indices.add(idx + offset)

    if not search_indices:
        search_indices.update(range(min(5, len(compact_lines))))

    found: list[str] = []
    for idx in sorted(search_indices):
        line = compact_lines[idx]
        for m in HANDLE_RE.finditer(line):
            found.append(m.group(0))

        lowered = line.lower()
        if "onedashid" in lowered:
            m = re.search(r"onedashid([A-Za-z0-9._-]{2,24})", line, flags=re.IGNORECASE)
            if m:
                found.append("@" + m.group(1))

    return found


def extract_ids_from_pil(img: Image.Image) -> list[str]:
    text_configs = [
        "--oem 3 --psm 11",
    ]
    tsv_configs = [
        "--oem 3 --psm 11",
        "--oem 3 --psm 6",
    ]

    bucket: dict[str, OCRMatch] = {}
    variants = generate_ocr_variants(img)

    for variant_name, variant in variants:
        for config in text_configs:
            raw_text = _ocr_text(variant, config=config)
            cleaned = normalize_ocr_text(raw_text)

            for handle in _extract_handles_from_text(cleaned):
                _add_candidate(bucket, handle, score=6.0, conf=None, source=f"{variant_name}:{config}:text")

    if not bucket:
        for variant_name, variant in variants[:2]:
            for config in tsv_configs:
                rows = _ocr_data_rows(variant, config=config)
                if not rows:
                    continue

                for line_index, line in enumerate(_group_lines(rows)):
                    compact = line["compact"]
                    if not compact:
                        continue

                    should_scan = "onedash" in compact.lower() or line_index < 5
                    if not should_scan:
                        continue

                    for handle in HANDLE_RE.findall(compact):
                        score = 12.0
                        if "top" in variant_name:
                            score += 1.0
                        if "left" in variant_name:
                            score += 0.5
                        _add_candidate(
                            bucket,
                            handle,
                            score=score,
                            conf=line["avg_conf"],
                            source=f"{variant_name}:{config}:line",
                        )

                    if "onedashid" in compact.lower():
                        m = re.search(r"onedashid([A-Za-z0-9._-]{2,24})", compact, flags=re.IGNORECASE)
                        if m:
                            score = 10.0
                            if "top" in variant_name:
                                score += 1.0
                            _add_candidate(
                                bucket,
                                "@" + m.group(1),
                                score=score,
                                conf=line["avg_conf"],
                                source=f"{variant_name}:{config}:onedash-line",
                            )

    candidates = sorted(bucket.values(), key=lambda c: (-c.score, -c.hits, -(c.max_conf or -1), len(c.text), c.text.lower()))
    ids = [c.text for c in candidates]
    return ids


def iter_image_entries_from_folder(folder: str | Path, recursive: bool = True) -> Iterable[tuple[str, Image.Image]]:
    root = Path(folder)
    iterator = root.rglob("*") if recursive else root.iterdir()
    for path in sorted(iterator):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            try:
                yield str(path.name if not recursive else path.relative_to(root)), Image.open(path).convert("RGB")
            except Exception:
                continue


def iter_image_entries_from_zip_bytes(data: bytes) -> Iterable[tuple[str, Image.Image]]:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for zi in z.infolist():
            if zi.is_dir():
                continue
            if Path(zi.filename).suffix.lower() in IMAGE_EXTS:
                try:
                    with z.open(zi) as entry:
                        yield zi.filename, Image.open(entry).convert("RGB")
                except Exception:
                    continue


def iter_image_entries_from_path(path: str | Path, recursive: bool = True) -> Iterable[tuple[str, Image.Image]]:
    p = Path(path)
    if p.is_dir():
        yield from iter_image_entries_from_folder(p, recursive=recursive)
        return
    if p.is_file() and p.suffix.lower() == ".zip":
        with p.open("rb") as fh:
            yield from iter_image_entries_from_zip_bytes(fh.read())
        return
    if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
        yield p.name, Image.open(p).convert("RGB")


def build_rows_from_entries(entries: Iterable[tuple[str, Image.Image]]) -> list[dict]:
    rows: list[dict] = []
    for name, img in entries:
        try:
            ids = extract_ids_from_pil(img)
            best_id = ids[0] if ids else ""
        except Exception as exc:
            best_id = ""
            ids = []

        rows.append(
            {
                "Filename": name,
                "Best ID": best_id,
                "ID(s) Found": ", ".join(ids),
            }
        )
    return rows
