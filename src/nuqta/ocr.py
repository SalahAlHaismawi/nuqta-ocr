"""Nuqta OCR: the main entry point."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from . import egyid, mrz
from .backends import MAX_NEW_TOKENS, is_ollama, make_backend
from .preprocess import load_image, plain, prepare
from .text import MODES, PROMPTS, clean, counting_sequence, looped, number_disagreements, numbers, to_ordinary_script, \
    trim_loops


@dataclass
class Page:
    text: str
    looped: bool = False          # even the last reading repeated itself (text was trimmed)
    fallback: bool = False        # the page was re-read at native size because the first reading failed
    escalated: bool = False       # the page was re-read with the fallback model (OCR(..., fallback_model=...))
    empty: bool = False           # nothing was read from an image that has ink on it
    failed: bool = False          # every reading failed (looped, counting or empty): send this page to a human
    # OCR(..., number_check_model=...): numbers the check model read differently, [(ours, theirs), ...]; check by hand
    numbers_disagree: list = field(default_factory=list)


def _bad(text: str, im: Image.Image) -> str | None:
    """Why a reading should be retried (None when it looks fine)."""
    if not text.strip():
        return "empty" if has_ink(im) else None
    if looped(text):
        return "looped"
    if counting_sequence(text, min_run=40):
        return "counting"
    return None


def has_ink(im: Image.Image, dark: int = 128, share: float = 0.002) -> bool:
    """True when more than `share` of the (downsampled) pixels are dark: a blank page legitimately reads as empty."""
    g = im.convert("L")
    g.thumbnail((400, 400))
    hist = g.histogram()
    return sum(hist[:dark]) > share * g.width * g.height


@dataclass
class Result:
    pages: list[Page]
    mode: str
    fields: dict = field(default_factory=dict)  # mode="id" only

    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.pages)

    def __str__(self) -> str:
        return self.text


def _pdf_pages(path: Path, dpi: int = 200) -> list[Image.Image]:
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(path))
    return [doc[i].render(scale=dpi / 72).to_pil().convert("RGB") for i in range(len(doc))]


MODELS = {"nuqta-0.8b": "SalahALHaismawi/Nuqta-Arabic-OCR-0.8B", "nuqta-4b": "SalahALHaismawi/Nuqta-Arabic-OCR-4B"}
OLLAMA_MODELS = {"nuqta-0.8b": "hf.co/SalahALHaismawi/Nuqta-Arabic-OCR-0.8B-GGUF:Q4_K_M",
                 "nuqta-4b": "hf.co/SalahALHaismawi/Nuqta-Arabic-OCR-4B-GGUF:Q4_K_M"}


class OCR:
    """Read Arabic documents.

        ocr = OCR("nuqta-0.8b")                   # or "nuqta-4b", a hub id or a local path
        ocr.read("page.jpg").text                 # as written: tashkeel only where printed
        ocr.read("scan.pdf", mode="markdown")     # headings, lists, HTML tables, every page
        ocr.read("passport.jpg", mode="id").fields

    Modes: as-written (default), bare (no tashkeel), markdown, id.
    backend: "auto" (a server when base_url is given, else vLLM when installed, else transformers), "transformers",
    "vllm", "openai" (any OpenAI-compatible server) or "ollama".

        OCR("nuqta-0.8b", base_url="http://localhost:8080/v1")    # llama-server / vLLM serve: no torch needed
        OCR("nuqta-0.8b", base_url="http://localhost:11434")      # Ollama (pulls the GGUF from Hugging Face)
        OCR("nuqta-0.8b", fallback_model="nuqta-4b")              # re-read failed pages with the 4B

    A page whose reading loops, counts or comes back empty (with ink on the page) is re-read at its native size, then
    with fallback_model if given; if every reading fails, Page.failed is set. `ocr.warnings` lists server settings
    that differ from the ones the model was measured with.
    """

    def __init__(self, model: str, backend: str = "auto", enlarge_pages: bool = True,
                 fallback_model: "str | OCR | None" = None, number_check_model: "str | OCR | None" = None,
                 **backend_kw):
        key = model.lower()
        key = "nuqta-" + key if "nuqta-" + key in MODELS else key  # "0.8b" / "4b" work as short names
        if backend == "auto" and backend_kw.get("base_url"):  # decide once, so the server is asked only once
            backend = "ollama" if is_ollama(backend_kw["base_url"]) else "openai"
        name = OLLAMA_MODELS.get(key, model) if backend == "ollama" else MODELS.get(key, model)
        self.backend = make_backend(name, backend, **backend_kw)
        self.enlarge_pages = enlarge_pages
        self._fallback = fallback_model
        self._checker = number_check_model
        self._fallback_args = (backend, enlarge_pages, backend_kw)

    @property
    def warnings(self) -> list[str]:
        return list(self.backend.warnings)

    def _load(self, spec):
        if isinstance(spec, str):
            backend, enlarge, kw = self._fallback_args
            return OCR(spec, backend=backend, enlarge_pages=enlarge, **kw)
        return spec

    @property
    def fallback(self) -> "OCR | None":
        """The fallback model, loaded on first use."""
        self._fallback = self._load(self._fallback)
        return self._fallback

    @property
    def number_checker(self) -> "OCR | None":
        """The second model that re-reads pages with numbers (number_check_model), loaded on first use."""
        self._checker = self._load(self._checker)
        return self._checker

    # -- reading
    def _gen(self, items: list[tuple[Image.Image, str]], max_new_tokens: int) -> list[str]:
        return [clean(t) for t in self.backend.generate(items, max_new_tokens)]

    def _read_images(self, images: list[Image.Image], prompt: str, max_new_tokens: int) -> list[Page]:
        first = [prepare(im, self.enlarge_pages) for im in images]
        pages = [Page(t) for t in self._gen([(im, prompt) for im in first], max_new_tokens)]
        bad = [i for i, p in enumerate(pages) if _bad(p.text, images[i])]
        # 1. re-read at the native size (when that is a different input: the same input gives the same greedy reading)
        redo = [i for i in bad if first[i].size != plain(images[i]).size]
        if redo:
            for i, t in zip(redo, self._gen([(plain(images[i]), prompt) for i in redo], max_new_tokens)):
                if not _bad(t, images[i]):
                    pages[i] = Page(t, fallback=True)
            bad = [i for i in bad if _bad(pages[i].text, images[i])]
        # 2. re-read with the fallback model
        if bad and self.fallback is not None:
            fb = self.fallback
            items = [(prepare(images[i], fb.enlarge_pages), prompt) for i in bad]
            for i, t in zip(bad, fb._gen(items, max_new_tokens)):
                if not _bad(t, images[i]):
                    pages[i] = Page(t, escalated=True)
            bad = [i for i in bad if _bad(pages[i].text, images[i])]
        # 3. still bad: keep the best we have, trimmed, and say so
        for i in bad:
            p = pages[i]
            why = _bad(p.text, images[i])
            p.failed = True
            p.empty = why == "empty"
            if why != "empty":
                p.text, p.looped = trim_loops(p.text), True
        return pages

    def _check_numbers(self, images: list[Image.Image], pages: list[Page], prompt: str, max_new_tokens: int) -> None:
        """Re-read pages that contain numbers with the check model; record where the two readings disagree."""
        chk = self.number_checker
        todo = [i for i, p in enumerate(pages) if numbers(p.text) and not p.failed]
        if not todo:
            return
        again = chk._gen([(prepare(images[i], chk.enlarge_pages), prompt) for i in todo], max_new_tokens)
        for i, t in zip(todo, again):
            if not _bad(t, images[i]):
                pages[i].numbers_disagree = number_disagreements(pages[i].text, t)

    def read(self, src, mode: str = "as-written", max_new_tokens: int = MAX_NEW_TOKENS, *, region=None,
             ordinary_script: bool = False) -> Result:
        """Read one image (path, bytes or PIL image) or a PDF (every page). See read_many for the options."""
        return self.read_many([src], mode, max_new_tokens, region=region, ordinary_script=ordinary_script)[0]

    def read_many(self, srcs: list, mode: str = "as-written", max_new_tokens: int = MAX_NEW_TOKENS, *, region=None,
                  ordinary_script: bool = False) -> list[Result]:
        """Read several files; with the vLLM backend and the servers they are batched.

        region:          (left, top, right, bottom) to read only that part of each image / PDF page: pixels, or
                         fractions of the width and height when all four are between 0 and 1 (e.g. (0, 0, 1, 0.5) is
                         the top half). PDF pages are rendered at 200 dpi.
        ordinary_script: map mushaf (Uthmani) spelling to ordinary spelling (alef wasla -> alef, small high letters
                         removed). For books that print Quranic verses in ordinary script: on line crops the model can
                         switch to mushaf spelling. Leave off for books printed in Uthmani script.
        """
        if mode not in MODES + ("id",):
            raise ValueError(f"mode must be one of {MODES + ('id',)}")
        prompt = PROMPTS["markdown" if mode == "id" else mode]
        images, owner = [], []
        for k, src in enumerate(srcs):
            if isinstance(src, (str, Path)) and str(src).lower().endswith(".pdf"):
                ims = _pdf_pages(Path(src))
            else:
                ims = [load_image(src)]
            if region is not None:
                ims = [crop_region(im, region) for im in ims]
            images += ims
            owner += [k] * len(ims)
        pages = self._read_images(images, prompt, max_new_tokens)
        if ordinary_script:
            for p in pages:
                p.text = to_ordinary_script(p.text)
        if self._checker is not None:
            self._check_numbers(images, pages, prompt, max_new_tokens)
        results = [Result([], mode) for _ in srcs]
        for k, p in zip(owner, pages):
            results[k].pages.append(p)
        if mode == "id":
            for r in results:
                r.fields = read_fields(r.text)
        return results


def crop_region(im: Image.Image, region) -> Image.Image:
    """Crop (left, top, right, bottom), in pixels or (all four in 0..1) in fractions of the image size."""
    left, top, right, bottom = region
    if all(0 <= v <= 1 for v in region) and any(isinstance(v, float) for v in region):
        left, right = left * im.width, right * im.width
        top, bottom = top * im.height, bottom * im.height
    box = (max(0, round(left)), max(0, round(top)), min(im.width, round(right)), min(im.height, round(bottom)))
    if box[2] - box[0] < 8 or box[3] - box[1] < 8:
        raise ValueError(f"region {region!r} is empty or outside the {im.width}x{im.height} image")
    return im.crop(box)


def read_fields(text: str) -> dict:
    """Structured fields from an ID / passport reading, with validity checks.

    mrz:      the machine-readable zone (passports, visas, TD1 cards): fields + ICAO check digits ("valid") and
              whether the number and dates also appear in the printed zone.
    egyptian: Egyptian national ID fields; the 14-digit national number is decoded and cross-checked against the
              printed birth date and sex ("nid": verified / agreed / check). "check" = a digit is probably misread.
    A failed check means: send this field to a human. Nothing is corrected silently."""
    out: dict = {}
    m = mrz.parse_mrz(text)
    if m:
        out["mrz"] = {k: v for k, v in m.items() if k != "lines"}
    e = egyid.parse(text)
    if e:
        conf: dict = {}
        egyid.check(e, conf)
        out["egyptian"] = {"fields": e, "checks": conf}
    return out
