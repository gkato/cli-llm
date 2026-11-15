#!/usr/bin/env python3
"""Run PaddleOCR and print clean text instead of the raw result dump.

`paddleocr ocr` prints each result as a Python dict full of numpy arrays
(boxes, polygons, scores). This wrapper uses the public PaddleOCR API and
writes only the recognised text, rebuilt into reading-order lines: fragments
that share a visual row are joined with spaces, rows are ordered top to
bottom, and pages are separated by a blank line.

Examples:
  .venv/bin/python scripts/paddleocr_text.py -i invoice.png
  .venv/bin/python scripts/paddleocr_text.py -i scan.pdf --min_score 0.6 -o scan.txt
  .venv/bin/python scripts/paddleocr_text.py -i ./images --format jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import warnings
from dataclasses import dataclass
from typing import Iterable, TextIO

_WHITESPACE = re.compile(r"\s+")


@dataclass
class Fragment:
    text: str
    score: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def height(self) -> float:
        return max(self.y2 - self.y1, 1.0)

    @property
    def center_y(self) -> float:
        return (self.y1 + self.y2) / 2


def clean_fragment(text: str) -> str:
    return _WHITESPACE.sub(" ", text).strip()


def extract_fragments(result, min_score: float) -> list[Fragment]:
    texts = result.get("rec_texts") or []
    scores = result.get("rec_scores")
    boxes = result.get("rec_boxes")
    fragments = []
    for i, raw in enumerate(texts):
        text = clean_fragment(str(raw))
        score = float(scores[i]) if scores is not None else 1.0
        if not text or score < min_score:
            continue
        if boxes is not None and len(boxes) > i:
            x1, y1, x2, y2 = (float(v) for v in boxes[i])
        else:
            # Without boxes, keep the model's order: one fragment per row.
            x1, y1, x2, y2 = 0.0, float(i), 1.0, float(i) + 1.0
        fragments.append(Fragment(text, score, x1, y1, x2, y2))
    return fragments


def group_lines(fragments: list[Fragment]) -> list[list[Fragment]]:
    """Group fragments whose vertical extents overlap into one visual row."""
    lines: list[list[Fragment]] = []
    for frag in sorted(fragments, key=lambda f: (f.center_y, f.x1)):
        if lines:
            row = lines[-1]
            row_y1 = min(f.y1 for f in row)
            row_y2 = max(f.y2 for f in row)
            overlap = min(row_y2, frag.y2) - max(row_y1, frag.y1)
            min_height = min(frag.height, min(f.height for f in row))
            if overlap >= 0.5 * min_height:
                row.append(frag)
                continue
        lines.append([frag])
    for row in lines:
        row.sort(key=lambda f: f.x1)
    return lines


def page_text(lines: list[list[Fragment]], merge_lines: bool) -> str:
    if merge_lines:
        return "\n".join(" ".join(f.text for f in row) for row in lines)
    return "\n".join(f.text for row in lines for f in row)


def iter_inputs(paths: Iterable[str]) -> Iterable[str]:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".pdf"}
    for path in paths:
        if os.path.isdir(path):
            for name in sorted(os.listdir(path)):
                if os.path.splitext(name)[1].lower() in exts:
                    yield os.path.join(path, name)
        else:
            yield path


def build_ocr(args):
    # Quiet Paddle's import-time and model-download chatter; stderr only.
    warnings.filterwarnings("ignore")
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    from paddleocr import PaddleOCR

    if args.quiet:
        for name in ("paddlex", "paddleocr", "ppocr"):
            logging.getLogger(name).setLevel(logging.ERROR)

    kwargs = dict(
        use_doc_orientation_classify=args.preprocess,
        use_doc_unwarping=args.preprocess,
        use_textline_orientation=args.preprocess,
    )
    for key in ("lang", "ocr_version", "device"):
        value = getattr(args, key)
        if value:
            kwargs[key] = value
    return PaddleOCR(**kwargs)


def write_text(out: TextIO, source: str, pages: list[str], multi_input: bool) -> None:
    body = "\n\n".join(p for p in pages if p)
    if multi_input:
        out.write(f"==> {source} <==\n")
    out.write(body + "\n")
    if multi_input:
        out.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="PaddleOCR with clean text output (no arrays, boxes or scores).",
    )
    parser.add_argument("-i", "--input", nargs="+", required=True,
                        help="Image(s), PDF(s), directories or URLs.")
    parser.add_argument("-o", "--output",
                        help="Write output to this file instead of stdout.")
    parser.add_argument("--format", choices=("text", "jsonl"), default="text",
                        help="text: plain lines (default). jsonl: one clean JSON "
                             "object per page with text and per-line scores.")
    parser.add_argument("--min_score", type=float, default=0.0,
                        help="Drop recognised fragments below this confidence (0-1).")
    parser.add_argument("--no_merge_lines", dest="merge_lines", action="store_false",
                        help="Print each detected fragment on its own line instead "
                             "of joining fragments on the same visual row.")
    parser.add_argument("--preprocess", action="store_true",
                        help="Enable document orientation, unwarping and text-line "
                             "orientation models (for rotated or photographed pages).")
    parser.add_argument("--lang", help="Recognition language, e.g. en, pt, ch.")
    parser.add_argument("--ocr_version", help="e.g. PP-OCRv6 (default), PP-OCRv5.")
    parser.add_argument("--device", help="e.g. cpu, gpu:0.")
    parser.add_argument("--verbose", dest="quiet", action="store_false",
                        help="Show PaddleOCR's own logging.")
    args = parser.parse_args(argv)

    if not 0.0 <= args.min_score <= 1.0:
        parser.error("--min_score must be between 0 and 1")

    ocr = build_ocr(args)
    inputs = list(iter_inputs(args.input))
    if not inputs:
        parser.error("no supported input files found")
    multi_input = len(inputs) > 1

    out = open(args.output, "w", encoding="utf-8") if args.output else sys.stdout
    try:
        for source in inputs:
            pages: list[str] = []
            for page_no, result in enumerate(ocr.predict_iter(source)):
                lines = group_lines(extract_fragments(result, args.min_score))
                text = page_text(lines, args.merge_lines)
                if args.format == "jsonl":
                    record = {
                        "input": source,
                        "page": result.get("page_index")
                        if result.get("page_index") is not None else page_no,
                        "text": text,
                        "lines": [
                            {
                                "text": " ".join(f.text for f in row),
                                "score": round(min(f.score for f in row), 4),
                            }
                            for row in lines
                        ],
                    }
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                else:
                    pages.append(text)
            if args.format == "text":
                write_text(out, source, pages, multi_input)
            out.flush()
    finally:
        if out is not sys.stdout:
            out.close()
        close = getattr(ocr, "close", None)
        if close:
            close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
