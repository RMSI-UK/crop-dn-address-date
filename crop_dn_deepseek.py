#!/usr/bin/env python3
"""Use DeepSeek to choose DN address/date OCR boxes, then crop them.

DeepSeek's public API is used as a text model here: each request sends OCR
lines with their indexes and bounding boxes. The model returns the OCR indexes
that correspond to the decision-notice site address and decision date.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openpyxl import load_workbook
from PIL import Image


DEFAULT_XLSX = Path("dn.xlsx")
DEFAULT_OCR = Path("scan-raw-amazon-ocrprep-paddle.jsonl")
DEFAULT_IMAGE_ROOT = Path("image")
DEFAULT_OUTPUT_DIR = Path("dn_crops_deepseek")
DEFAULT_MODEL = "deepseek-v4-flash"
DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"


@dataclass
class CropChoice:
    status: str
    indexes: list[int]
    text: str
    reason: str
    confidence: float


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def clean_text(value: Any) -> str:
    text = str(value or "").replace("\r", " ").replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip(" \t,;")


def safe_stem(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(value).stem).strip("_") or "image"


def read_dn_rows(xlsx_path: Path) -> list[dict[str, str]]:
    wb = load_workbook(xlsx_path, read_only=True, data_only=True)
    ws = wb.active
    raw_rows = list(ws.iter_rows(values_only=True))
    if not raw_rows:
        return []
    headers = [str(cell or "").strip() for cell in raw_rows[0]]
    rows: list[dict[str, str]] = []
    for values in raw_rows[1:]:
        row = {headers[idx]: "" if value is None else str(value) for idx, value in enumerate(values)}
        image_value = row.get("dn_image") or row.get("dn_file_name") or ""
        for image_name in str(image_value).split("|"):
            image_name = image_name.strip()
            if not image_name:
                continue
            item = dict(row)
            item["dn_image"] = image_name
            rows.append(item)
    return rows


def load_ocr_for_images(ocr_path: Path, images: set[str]) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    with ocr_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            obj = json.loads(line)
            image = clean_text(obj.get("image"))
            if image in images:
                found[image] = obj
                if len(found) == len(images):
                    break
    return found


def index_images(image_root: Path) -> dict[str, Path]:
    by_name: dict[str, Path] = {}
    if not image_root.exists():
        return by_name
    for path in image_root.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}:
            by_name.setdefault(path.name, path)
    return by_name


def resolve_image_path(image_root: Path, image_index: dict[str, Path], ocr_obj: dict[str, Any], image_name: str) -> Path | None:
    rel = clean_text(ocr_obj.get("image_path"))
    if rel:
        candidate = image_root / rel
        if candidate.exists():
            return candidate
    candidate = image_root / image_name
    if candidate.exists():
        return candidate
    return image_index.get(image_name)


def result_text(result: dict[str, Any]) -> str:
    return clean_text(result.get("text"))


def result_bbox(result: dict[str, Any]) -> tuple[int, int, int, int] | None:
    bbox = result.get("bbox")
    if isinstance(bbox, list) and len(bbox) == 4:
        vals = [int(round(float(v))) for v in bbox]
        return min(vals[0], vals[2]), min(vals[1], vals[3]), max(vals[0], vals[2]), max(vals[1], vals[3])
    polygon = result.get("polygon")
    if isinstance(polygon, list) and polygon:
        xs = [float(p[0]) for p in polygon if isinstance(p, list) and len(p) >= 2]
        ys = [float(p[1]) for p in polygon if isinstance(p, list) and len(p) >= 2]
        if xs and ys:
            return int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
    return None


def union_bbox(results: list[dict[str, Any]], indexes: list[int]) -> tuple[int, int, int, int] | None:
    boxes: list[tuple[int, int, int, int]] = []
    for idx in indexes:
        if 0 <= idx < len(results):
            box = result_bbox(results[idx])
            if box is not None:
                boxes.append(box)
    if not boxes:
        return None
    return min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)


def ocr_max_bbox(results: list[dict[str, Any]]) -> tuple[int, int]:
    max_x = 0
    max_y = 0
    for result in results:
        box = result_bbox(result)
        if box is not None:
            max_x = max(max_x, box[2])
            max_y = max(max_y, box[3])
    return max_x, max_y


def coordinate_scale(ocr_obj: dict[str, Any], image_size: tuple[int, int]) -> float:
    max_x, max_y = ocr_max_bbox(ocr_obj.get("results") or [])
    if not max_x or not max_y:
        return 1.0
    ratio_x = image_size[0] / max_x
    ratio_y = image_size[1] / max_y
    avg = (ratio_x + ratio_y) / 2
    spread = abs(ratio_x - ratio_y) / max(avg, 0.01)
    if avg >= 1.35 and spread <= 0.18:
        return avg
    return 1.0


def scale_bbox(box: tuple[int, int, int, int], scale: float) -> tuple[int, int, int, int]:
    if scale == 1.0:
        return box
    x1, y1, x2, y2 = box
    return int(round(x1 * scale)), int(round(y1 * scale)), int(round(x2 * scale)), int(round(y2 * scale))


def expand_bbox(box: tuple[int, int, int, int], image_size: tuple[int, int], margin: int) -> tuple[int, int, int, int]:
    width, height = image_size
    x1, y1, x2, y2 = box
    return max(0, x1 - margin), max(0, y1 - margin), min(width, x2 + margin), min(height, y2 + margin)


def crop_save(image_path: Path, box: tuple[int, int, int, int], output_path: Path, margin: int) -> tuple[int, int, int, int]:
    with Image.open(image_path) as img:
        crop_box = expand_bbox(box, img.size, margin)
        crop = img.crop(crop_box)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        crop.save(output_path)
        return crop_box


def ocr_lines_for_prompt(ocr_obj: dict[str, Any], max_lines: int = 180) -> list[dict[str, Any]]:
    lines: list[dict[str, Any]] = []
    for idx, result in enumerate(ocr_obj.get("results") or []):
        text = result_text(result)
        box = result_bbox(result)
        if not text or box is None:
            continue
        lines.append({"i": idx, "text": text, "bbox": list(box)})
    if len(lines) <= max_lines:
        return lines
    # Keep all likely useful lines plus surrounding context.
    useful: set[int] = set()
    pattern = re.compile(
        r"situat|sitate|stuate|known|knou|land|road|street|lane|close|dated|dad|date|day|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|19\d{2}|1980",
        re.I,
    )
    for pos, line in enumerate(lines):
        if pattern.search(line["text"]):
            for near in range(max(0, pos - 4), min(len(lines), pos + 7)):
                useful.add(near)
    selected = [lines[pos] for pos in sorted(useful)]
    return selected[:max_lines] if selected else lines[:max_lines]


def build_prompt(ocr_obj: dict[str, Any]) -> str:
    lines = ocr_lines_for_prompt(ocr_obj)
    return (
        "You are selecting OCR boxes from a Sheffield planning decision notice (DN).\n"
        "Return ONLY valid JSON. Do not explain outside JSON.\n\n"
        "Task:\n"
        "1. Pick the OCR line indexes that contain the correct site/property address of the DN.\n"
        "   The address is usually immediately after a fuzzy 'situate at' / 'situate at and known as' phrase.\n"
        "   Include all OCR indexes needed for the complete address, often the marker line and following line(s).\n"
        "   Do NOT choose applicant/agent postal address, certificate owner/tenant address, form labels, conditions text, or notes.\n"
        "2. Pick the OCR line indexes that contain the decision date block.\n"
        "   This is the 'Dated this ... day of ... year' block near the decision signature.\n"
        "   Include 'Dated this' and the following date words/year. Do NOT choose 'application dated ...'.\n\n"
        "For each choice, include confidence as a number from 0 to 1.\n"
        "Use high confidence when the marker phrase and surrounding text clearly identify the correct field.\n"
        "Use lower confidence when OCR is ambiguous, incomplete, or several possible fields compete.\n\n"
        "JSON schema:\n"
        "{\"address\":{\"status\":\"found|not_found\",\"indexes\":[int],\"text\":\"...\",\"reason\":\"...\",\"confidence\":0.0},"
        "\"date\":{\"status\":\"found|not_found\",\"indexes\":[int],\"text\":\"...\",\"reason\":\"...\",\"confidence\":0.0}}\n\n"
        "OCR lines:\n"
        + json.dumps(lines, ensure_ascii=False)
    )


def parse_json_response(content: str) -> dict[str, Any]:
    content = content.strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*", "", content)
        content = re.sub(r"\s*```$", "", content)
    match = re.search(r"\{.*\}", content, flags=re.S)
    if not match:
        raise ValueError(f"No JSON object in response: {content[:300]}")
    return json.loads(match.group(0))


def call_deepseek(prompt: str, api_key: str, model: str, timeout: int, retries: int) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You identify address/date OCR line indexes and return strict JSON only."},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "temperature": 0,
    }
    data = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(DEEPSEEK_URL, data=data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as response:
                obj = json.loads(response.read().decode("utf-8"))
            content = obj["choices"][0]["message"]["content"]
            return parse_json_response(content)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, KeyError, ValueError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt >= retries:
                break
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"DeepSeek request failed: {last_error}")


def choice_from_obj(obj: dict[str, Any], key: str) -> CropChoice:
    part = obj.get(key) if isinstance(obj, dict) else None
    if not isinstance(part, dict):
        return CropChoice("not_found", [], "", "missing_json_part", 0.0)
    indexes = part.get("indexes") or []
    clean_indexes = [int(idx) for idx in indexes if isinstance(idx, int) or str(idx).isdigit()]
    try:
        confidence = float(part.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))
    return CropChoice(
        clean_text(part.get("status") or "not_found"),
        clean_indexes,
        clean_text(part.get("text")),
        clean_text(part.get("reason")),
        confidence,
    )


def selected_boxes(results: list[dict[str, Any]], indexes: list[int]) -> list[tuple[int, int, int, int]]:
    boxes: list[tuple[int, int, int, int]] = []
    for idx in indexes:
        if 0 <= idx < len(results):
            box = result_bbox(results[idx])
            if box is not None:
                boxes.append(box)
    return boxes


def median_line_height(boxes: list[tuple[int, int, int, int]]) -> int:
    heights = sorted(max(1, y2 - y1) for _x1, y1, _x2, y2 in boxes)
    if not heights:
        return 24
    return heights[len(heights) // 2]


def maybe_complete_date_indexes(results: list[dict[str, Any]], indexes: list[int]) -> list[int]:
    selected_text = " ".join(result_text(results[idx]) for idx in indexes if 0 <= idx < len(results))
    if re.search(r"\b(19|20)\d{2}\b|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec", selected_text, re.I):
        return indexes

    dated_boxes = []
    for idx in indexes:
        if 0 <= idx < len(results) and re.search(r"dat|dad", result_text(results[idx]), re.I):
            box = result_bbox(results[idx])
            if box is not None:
                dated_boxes.append((idx, box))
    if not dated_boxes:
        return indexes

    extra: list[tuple[int, int]] = []
    for _idx, box in dated_boxes:
        x1, y1, x2, y2 = box
        line_h = max(12, y2 - y1)
        center_y = (y1 + y2) / 2
        for other_idx, result in enumerate(results):
            if other_idx in indexes:
                continue
            other_box = result_bbox(result)
            text = result_text(result)
            if other_box is None or not text:
                continue
            ox1, oy1, _ox2, oy2 = other_box
            other_center_y = (oy1 + oy2) / 2
            same_line = abs(other_center_y - center_y) <= line_h * 1.7
            to_right = ox1 >= x1 - line_h and ox1 <= x2 + line_h * 28
            looks_like_date = re.search(r"\b(day|of|19\d{2}|20\d{2}|\d{1,2}(st|nd|rd|th)?|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)", text, re.I)
            if same_line and to_right and looks_like_date:
                extra.append((abs(ox1 - x2), other_idx))

    completed = list(indexes)
    for _distance, idx in sorted(extra)[:3]:
        if idx not in completed:
            completed.append(idx)
    return completed


def indexes_for_crop(results: list[dict[str, Any]], choice: CropChoice, kind: str) -> list[int]:
    if choice.status != "found" or not choice.indexes:
        return []
    indexes = maybe_complete_date_indexes(results, choice.indexes) if kind == "date" else choice.indexes
    return [idx for idx in indexes if 0 <= idx < len(results)]


def ocr_lines_json(results: list[dict[str, Any]], indexes: list[int], scale: float) -> list[dict[str, Any]]:
    lines: list[dict[str, Any]] = []
    for idx in indexes:
        if not 0 <= idx < len(results):
            continue
        box = result_bbox(results[idx])
        item: dict[str, Any] = {
            "index": idx,
            "text": result_text(results[idx]),
            "bbox": list(box) if box is not None else None,
        }
        if box is not None:
            item["scaled_bbox"] = list(scale_bbox(box, scale))
        lines.append(item)
    return lines


def target_box(results: list[dict[str, Any]], choice: CropChoice, kind: str) -> tuple[int, int, int, int] | None:
    indexes = indexes_for_crop(results, choice, kind)
    if not indexes:
        return None
    box = union_bbox(results, indexes)
    if box is None:
        return None
    x1, y1, x2, y2 = box
    line_h = median_line_height(selected_boxes(results, indexes))
    pad_x = max(18, min(60, round(line_h * 1.30)))
    pad_y = max(12, min(40, round(line_h * 0.75)))
    return max(0, x1 - pad_x), max(0, y1 - pad_y), x2 + pad_x, y2 + pad_y


def existing_manifest(path: Path, fieldnames: list[str]) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows: dict[str, dict[str, str]] = {}
        for row in csv.DictReader(handle):
            clean_row = {name: row.get(name, "") for name in fieldnames}
            rows[clean_row["dn_image"]] = clean_row
        return rows


def read_json_field(value: str) -> Any:
    if not value:
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def json_manifest_record(row: dict[str, str]) -> dict[str, Any]:
    return {
        "oachargeid": row.get("oachargeid", ""),
        "dn_image": row.get("dn_image", ""),
        "source_image": row.get("source_image", ""),
        "error": row.get("error", ""),
        "address": {
            "status": row.get("address_status", ""),
            "confidence": read_json_field(row.get("address_confidence", "")) or 0.0,
            "indexes": read_json_field(row.get("address_indexes", "")) or [],
            "text": row.get("address_text", ""),
            "reason": row.get("address_reason", ""),
            "bbox": read_json_field(row.get("address_bbox", "")),
            "crop": row.get("address_crop", ""),
            "ocr_lines": read_json_field(row.get("address_ocr_json", "")) or [],
        },
        "date": {
            "status": row.get("date_status", ""),
            "confidence": read_json_field(row.get("date_confidence", "")) or 0.0,
            "indexes": read_json_field(row.get("date_indexes", "")) or [],
            "text": row.get("date_text", ""),
            "reason": row.get("date_reason", ""),
            "bbox": read_json_field(row.get("date_bbox", "")),
            "crop": row.get("date_crop", ""),
            "ocr_lines": read_json_field(row.get("date_ocr_json", "")) or [],
        },
    }


def run(args: argparse.Namespace) -> None:
    load_dotenv(Path(".env"))
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("Missing DEEPSEEK_API_KEY. Put it in PowerShell env var or D:\\Sheffield_Address\\.env")

    rows = read_dn_rows(args.xlsx)
    if args.only_oachargeids:
        allowed_ids = {value.strip() for value in args.only_oachargeids.split(",") if value.strip()}
        rows = [row for row in rows if row.get("oachargeid", "").strip() in allowed_ids]
    if args.only_images:
        allowed_images = {value.strip() for value in args.only_images.split(",") if value.strip()}
        rows = [row for row in rows if row.get("dn_image", "").strip() in allowed_images]
    if args.limit:
        rows = rows[: args.limit]
    needed = {row["dn_image"] for row in rows}
    ocr_by_image = load_ocr_for_images(args.ocr, needed)
    image_index = index_images(args.image_root)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "deepseek_crop_manifest.csv"
    fieldnames = [
        "oachargeid",
        "dn_image",
        "source_image",
        "address_status",
        "date_status",
        "address_confidence",
        "date_confidence",
        "address_indexes",
        "date_indexes",
        "address_text",
        "date_text",
        "address_reason",
        "date_reason",
        "address_ocr_json",
        "date_ocr_json",
        "address_bbox",
        "date_bbox",
        "address_crop",
        "date_crop",
        "error",
    ]
    previous = existing_manifest(manifest_path, fieldnames) if args.resume else {}
    out_rows: list[dict[str, str]] = []
    stats = {"rows": len(rows), "api_calls": 0, "address_crops": 0, "date_crops": 0, "skipped_previous": 0}

    def process_row(row: dict[str, str]) -> tuple[dict[str, str], dict[str, int]]:
        image_name = row["dn_image"]
        local_stats = {"api_calls": 0, "address_crops": 0, "date_crops": 0, "skipped_previous": 0}
        if args.resume and image_name in previous and not args.force:
            local_stats["skipped_previous"] = 1
            return previous[image_name], local_stats

        out = {name: "" for name in fieldnames}
        out["oachargeid"] = row.get("oachargeid", "")
        out["dn_image"] = image_name
        ocr_obj = ocr_by_image.get(image_name)
        if ocr_obj is None:
            out["address_status"] = "missing_ocr"
            out["date_status"] = "missing_ocr"
            return out, local_stats
        image_path = resolve_image_path(args.image_root, image_index, ocr_obj, image_name)
        if image_path is None:
            out["address_status"] = "missing_image"
            out["date_status"] = "missing_image"
            return out, local_stats
        out["source_image"] = str(image_path)

        try:
            decision = call_deepseek(build_prompt(ocr_obj), api_key, args.model, args.timeout, args.retries)
            local_stats["api_calls"] += 1
            address_choice = choice_from_obj(decision, "address")
            date_choice = choice_from_obj(decision, "date")
            out["address_status"] = address_choice.status
            out["date_status"] = date_choice.status
            out["address_confidence"] = f"{address_choice.confidence:.3f}"
            out["date_confidence"] = f"{date_choice.confidence:.3f}"
            out["address_indexes"] = json.dumps(address_choice.indexes)
            out["date_indexes"] = json.dumps(date_choice.indexes)
            out["address_text"] = address_choice.text
            out["date_text"] = date_choice.text
            out["address_reason"] = address_choice.reason
            out["date_reason"] = date_choice.reason

            results = ocr_obj.get("results") or []
            with Image.open(image_path) as source_img:
                scale = coordinate_scale(ocr_obj, source_img.size)

            stem = f"{row.get('oachargeid', '')}_{safe_stem(image_name)}".strip("_")
            for kind, choice in (("address", address_choice), ("date", date_choice)):
                selected_indexes = indexes_for_crop(results, choice, kind)
                if selected_indexes:
                    out[f"{kind}_indexes"] = json.dumps(selected_indexes)
                    out[f"{kind}_ocr_json"] = json.dumps(ocr_lines_json(results, selected_indexes, scale), ensure_ascii=False)
                box = target_box(results, choice, kind)
                if box is None:
                    if out[f"{kind}_status"] == "found":
                        out[f"{kind}_status"] = "no_bbox"
                    continue
                box = scale_bbox(box, scale)
                out_path = args.output_dir / kind / f"{stem}_{kind}.jpg"
                crop_box = crop_save(image_path, box, out_path, args.margin)
                out[f"{kind}_bbox"] = json.dumps(crop_box)
                out[f"{kind}_crop"] = str(out_path)
                local_stats[f"{kind}_crops"] += 1
        except Exception as exc:
            out["error"] = str(exc)
            out["address_status"] = out["address_status"] or "error"
            out["date_status"] = out["date_status"] or "error"

        if args.sleep:
            time.sleep(args.sleep)
        return out, local_stats

    if args.workers <= 1:
        for row in rows:
            out, local_stats = process_row(row)
            out_rows.append(out)
            for key, value in local_stats.items():
                stats[key] += value
    else:
        indexed_results: dict[int, dict[str, str]] = {}
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            future_to_index = {executor.submit(process_row, row): idx for idx, row in enumerate(rows)}
            completed = 0
            for future in as_completed(future_to_index):
                idx = future_to_index[future]
                out, local_stats = future.result()
                indexed_results[idx] = out
                completed += 1
                for key, value in local_stats.items():
                    stats[key] += value
                if completed % args.progress_every == 0 or completed == len(rows):
                    errors = sum(1 for row_out in indexed_results.values() if row_out.get("error"))
                    print(
                        f"[progress] completed={completed}/{len(rows)} api_calls={stats['api_calls']} errors={errors}",
                        flush=True,
                    )
        out_rows.extend(indexed_results[idx] for idx in sorted(indexed_results))

    if args.resume:
        seen = {row["dn_image"] for row in out_rows}
        for image_name, row in previous.items():
            if image_name not in seen:
                out_rows.append(row)

    with manifest_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    json_manifest_path = args.output_dir / "deepseek_crop_manifest.json"
    with json_manifest_path.open("w", encoding="utf-8") as handle:
        json.dump([json_manifest_record(row) for row in out_rows], handle, ensure_ascii=False, indent=2)

    print(
        " ".join(
            [
                f"rows={stats['rows']}",
                f"api_calls={stats['api_calls']}",
                f"skipped_previous={stats['skipped_previous']}",
                f"address_crops={stats['address_crops']}",
                f"date_crops={stats['date_crops']}",
                f"manifest={manifest_path}",
                f"json_manifest={json_manifest_path}",
            ]
        )
    )

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Use DeepSeek OCR-line selection to crop DN address/date snippets.")
    parser.add_argument("--xlsx", type=Path, default=DEFAULT_XLSX)
    parser.add_argument("--ocr", type=Path, default=DEFAULT_OCR)
    parser.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--margin", type=int, default=12)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--workers", type=int, default=1, help="Concurrent DeepSeek requests in one Python process.")
    parser.add_argument("--progress-every", type=int, default=25, help="Progress interval when --workers > 1.")
    parser.add_argument("--only-oachargeids", default="", help="Comma-separated oachargeid values to process.")
    parser.add_argument("--only-images", default="", help="Comma-separated dn_image file names to process.")
    parser.add_argument("--limit", type=int, default=0, help="Process only the first N rows for testing.")
    parser.add_argument("--resume", action="store_true", help="Skip rows already present in the manifest.")
    parser.add_argument("--force", action="store_true", help="Reprocess rows even if --resume finds them.")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
