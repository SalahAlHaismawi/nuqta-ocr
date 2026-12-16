"""nuqta read FILE_OR_DIR [...] [--mode as-written|bare|markdown|id] [--format text|json|hocr] [--server URL]
           [--out-dir DIR] [--region L,T,R,B] [--ordinary-script] [--fallback-model M] [--check-numbers M]"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from .backends import BACKENDS
from .text import MODES

DEFAULT_MODEL = "nuqta-0.8b"


INPUT_EXT = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp", ".gif"}
OUT_EXT = {"text": ".txt", "json": ".json", "hocr": ".hocr"}


def _inputs(args: list[str]) -> list[tuple[str, Path]]:
    """Files as given, and every image / PDF under a directory: [(path, path relative to its argument), ...]."""
    out = []
    for arg in args:
        d = Path(arg)
        if d.is_dir():
            out += [(str(f), f.relative_to(d)) for f in sorted(d.rglob("*"))
                    if f.is_file() and f.suffix.lower() in INPUT_EXT]
        else:
            out.append((arg, Path(d.name)))
    return out


def _region(spec: str | None):
    if not spec:
        return None
    try:
        vals = [float(v) for v in spec.split(",")]
    except ValueError:
        vals = []
    if len(vals) != 4:
        raise SystemExit(f"nuqta: --region needs four numbers L,T,R,B, got {spec!r}")
    return tuple(vals) if all(0 <= v <= 1 for v in vals) else tuple(int(v) for v in vals)


def _render(f: str, res, out_format: str) -> str:
    if out_format == "json":
        return json.dumps({"file": f, "mode": res.mode, "text": res.text, "fields": res.fields,
                           "pages": [vars(p) for p in res.pages]}, ensure_ascii=False, default=str)
    text = res.text
    if res.fields:
        text += "\n" + json.dumps(res.fields, ensure_ascii=False, indent=1, default=str)
    return text


def _notes(f: str, res) -> list[str]:
    notes = []
    for i, p in enumerate(res.pages):
        if p.failed:
            notes.append(f"{f} page {i + 1}: could not read cleanly (check by hand)")
        for ours, theirs in p.numbers_disagree:
            notes.append(f"{f} page {i + 1}: numbers differ: {ours or '-'} vs {theirs or '-'} (check by hand)")
    return notes


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="nuqta", description="Nuqta OCR: Arabic document OCR with faithful tashkeel")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("read", help="read images / PDFs (or folders of them) and print or save the text")
    r.add_argument("files", nargs="+", help="images, PDFs or folders (read recursively)")
    r.add_argument("--mode", default="as-written", choices=MODES + ("id",))
    r.add_argument("--model", default=DEFAULT_MODEL)
    r.add_argument("--backend", default="auto", choices=list(BACKENDS))
    r.add_argument("--server", metavar="URL", help="read through a running server instead of loading the model: "
                   "http://localhost:8080/v1 (llama-server, vLLM serve, LM Studio) or http://localhost:11434 (Ollama)")
    r.add_argument("--fallback-model", metavar="MODEL", help="re-read pages that fail (loop, empty) with this model, "
                   "e.g. nuqta-4b")
    r.add_argument("--check-numbers", metavar="MODEL", help="re-read pages with numbers with a second model (e.g. "
                   "nuqta-4b) and report where the numbers differ")
    r.add_argument("--region", metavar="L,T,R,B", help="read only this box of each image / page: pixels, or fractions "
                   "0-1 (0,0,1,0.5 = top half)")
    r.add_argument("--ordinary-script", action="store_true", help="map mushaf (Uthmani) spelling to ordinary spelling "
                   "(for books that print verses in ordinary script)")
    r.add_argument("--out-dir", metavar="DIR", help="save one output file per input here (folders mirrored) instead "
                   "of printing; files already done are skipped, so an interrupted run resumes")
    r.add_argument("--overwrite", action="store_true", help="with --out-dir: read again files that are already done")
    r.add_argument("--no-enlarge", action="store_true", help="read pages at their native size")
    r.add_argument("--format", default="text", choices=["text", "json", "hocr"],
                   help="output format; hocr implies line layout")
    r.add_argument("--json", action="store_true", help="alias for --format json")
    a = ap.parse_args(argv)
    if a.json and a.format != "text":
        ap.error("--json cannot be combined with --format")
    out_format = "json" if a.json else a.format
    if out_format == "hocr" and a.mode not in ("as-written", "bare"):
        ap.error("--format hocr needs --mode as-written or bare")
    if out_format == "hocr" and a.region:
        ap.error("--region cannot be combined with --format hocr")
    region = _region(a.region)
    inputs = _inputs(a.files)
    if not inputs:
        ap.error("no images or PDFs found")

    from .ocr import OCR

    kw = {"base_url": a.server} if a.server else {}
    ocr = OCR(a.model, backend=a.backend, enlarge_pages=not a.no_enlarge, fallback_model=a.fallback_model,
              number_check_model=a.check_numbers, **kw)
    read_kw = {}
    if region is not None:
        read_kw["region"] = region
    if a.ordinary_script:
        read_kw["ordinary_script"] = True

    def hocr(files: list[str]) -> str:
        from .hocr import to_hocr
        from .layout import LineResult, read_lines

        line_results = read_lines(ocr, files, mode=a.mode, **({"ordinary_script": True} if a.ordinary_script else {}))
        pages = [page for result in line_results for page in result.pages]
        return to_hocr(LineResult(pages=pages, mode=a.mode), title=", ".join(files))

    if a.out_dir:
        _batch(a, ocr, inputs, out_format, read_kw, hocr)
        return
    files = [f for f, _ in inputs]
    if out_format == "hocr":
        print(hocr(files))
        return
    results = ocr.read_many(files, mode=a.mode, **read_kw)
    for f, res in zip(files, results):
        if out_format != "json" and len(files) > 1:
            print(f"==> {f} <==")
        print(_render(f, res, out_format))
    sys.stdout.flush()
    notes = [n for f, res in zip(files, results) for n in _notes(f, res)]
    for n in notes:
        print("nuqta: " + n, file=sys.stderr)


def _dest_names(rels: list[Path], ext: str) -> list[Path]:
    """Output name per input. Inputs that would share a name (scan.pdf and scan.jpg, or the same file name from two
    folders given on the command line) keep their full name (scan.pdf.txt), then get -2, -3, ... so no output is
    overwritten or wrongly skipped as already done."""
    from collections import Counter

    base = [r.with_suffix(ext) for r in rels]
    seen = Counter(base)
    names = [r.with_name(r.name + ext) if seen[b] > 1 else b for r, b in zip(rels, base)]
    used: Counter = Counter()
    out = []
    for nm in names:
        used[nm] += 1
        out.append(nm if used[nm] == 1 else nm.with_name(f"{nm.name[:-len(ext)]}-{used[nm]}{ext}"))
    return out


def _batch(a, ocr, inputs, out_format, read_kw, hocr) -> None:
    """One file at a time into --out-dir, skipping finished ones; failures are listed, never stop the run."""
    out_dir = Path(a.out_dir)
    ext = ".md" if out_format == "text" and a.mode == "markdown" else OUT_EXT[out_format]
    done = skipped = 0
    problems: list[str] = []
    dests = _dest_names([rel for _, rel in inputs], ext)
    for n, ((f, rel), name) in enumerate(zip(inputs, dests), 1):
        dest = out_dir / name
        if dest.exists() and not a.overwrite:
            skipped += 1
            continue
        t0 = time.time()
        try:
            if out_format == "hocr":
                body = hocr([f])
                notes = []
            else:
                res = ocr.read(f, mode=a.mode, **read_kw)
                body, notes = _render(f, res, out_format), _notes(f, res)
        except Exception as e:  # a broken file must not stop a long batch
            problems.append(f"{f}: {type(e).__name__}: {e}")
            print(f"[{n}/{len(inputs)}] {f}: ERROR {e}", file=sys.stderr)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        tmp.write_text(body + "\n", encoding="utf-8")
        os.replace(tmp, dest)  # a file in out-dir is always complete: safe to resume
        done += 1
        problems += notes
        print(f"[{n}/{len(inputs)}] {f} -> {dest} ({time.time() - t0:.1f} s)" + (f", {len(notes)} to check" if notes else ""),
              file=sys.stderr)
    if problems:
        (out_dir / "_to_check.txt").write_text("\n".join(problems) + "\n", encoding="utf-8")
    print(f"nuqta: {done} read, {skipped} already done, {len(problems)} to check"
          + (f" (listed in {out_dir / '_to_check.txt'})" if problems else ""), file=sys.stderr)


if __name__ == "__main__":
    main()
