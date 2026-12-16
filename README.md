<p align="center"><img src="https://raw.githubusercontent.com/SalahAlHaismawi/nuqta-ocr/main/assets/nuqta_logo.png" alt="Nuqta OCR" width="440"></p>

# Nuqta OCR: open-source Arabic OCR

Accurate Arabic document OCR with **faithful tashkeel**, in two open models: **Nuqta-Arabic-OCR 4B** (#1 on KITAB-Bench and Misraj-DocOCR among published results) and **Nuqta-Arabic-OCR 0.8B** (best for its size: ahead of Gemini-2.0-Flash on KITAB-Bench, just behind Misraj's Baseer v2 on Misraj-DocOCR, runs on phones).

- Reads books, scans, official documents, tables, IDs and passports
- Copies the tashkeel printed on the page and almost never adds any (0.08–0.16 invented marks per 100 letters)
- Markdown output with HTML tables, in reading order
- Runs on-premises on a single GPU, or fully offline on Android and iPhone: your documents never leave your network

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SalahAlHaismawi/nuqta-ocr/blob/main/examples/nuqta_quickstart.ipynb)
[![Open In Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/SalahAlHaismawi/nuqta-ocr/blob/main/examples/nuqta_quickstart.ipynb)

Website: [https://salahalhaismawi.github.io/nuqta-ocr/](https://salahalhaismawi.github.io/nuqta-ocr/) · [Arabic OCR benchmarks compared](https://salahalhaismawi.github.io/nuqta-ocr/best-arabic-ocr/) · [guides](https://salahalhaismawi.github.io/nuqta-ocr/guides/) · [demo](https://huggingface.co/spaces/SalahALHaismawi/Nuqta-Arabic-OCR)

<div dir="rtl">

**بالعربية:** «نقطة» مكتبة ونماذج مفتوحة المصدر للتعرف الضوئي على النص العربي (OCR عربي). تحوّل صور الصفحات والمستندات الممسوحة
ضوئيًا وملفات PDF إلى نص أو Markdown، وتستخرج الجداول، وتقرأ البطاقات الشخصية وجوازات السفر، وتنقل التشكيل المطبوع كما هو.
النموذج 4B هو الأول على معياري KITAB-Bench وMisraj-DocOCR بين النتائج المنشورة. [جرّبه مجانًا](https://huggingface.co/spaces/SalahALHaismawi/Nuqta-Arabic-OCR).

</div>

## Install

```bash
pip install "nuqta-ocr[vllm]"   # recommended: fast, batched (Linux + NVIDIA GPU)
pip install "nuqta-ocr[fast]"   # transformers + fast kernels (no vLLM needed)
pip install "nuqta-ocr[torch]"  # transformers only (slow on long pages)
pip install nuqta-ocr           # light client, no torch: reads through llama-server, vLLM serve or Ollama
```

From 0.4.0, plain `pip install nuqta-ocr` no longer installs torch. If you ran the model in-process with 0.3, install
`nuqta-ocr[torch]` (or `[fast]` / `[vllm]`).

## Quick start

```python
from nuqta import OCR

if __name__ == "__main__":          # required with the vLLM backend (it starts worker processes)
    ocr = OCR("nuqta-0.8b")              # or "nuqta-4b" (most accurate)

    print(ocr.read("page.jpg").text)                        # as written: tashkeel only where printed
    print(ocr.read("scan.pdf", mode="markdown").text)       # headings, lists, HTML tables; every page
    print(ocr.read("passport.jpg", mode="id").fields)       # MRZ fields + check digits

    results = ocr.read_many(["a.jpg", "b.png", "c.pdf"])    # batched with vLLM
```

Command line:

```bash
nuqta read page.jpg
nuqta read scan.pdf --mode markdown
nuqta read passport.jpg --mode id --json
nuqta read scan.pdf --fallback-model nuqta-4b     # re-read pages that fail with the 4B
nuqta read form.jpg --region 0,0,1,0.3            # only the top 30% (fractions, or pixels L,T,R,B)
nuqta read invoice.pdf --check-numbers nuqta-4b   # a second model re-reads pages with numbers; differences reported
```

### Large jobs

Point `nuqta read` at folders and save one file per input. Finished files are skipped, so an interrupted run picks up
where it stopped; pages to check by hand (failed readings, numbers the two models read differently) are listed in
`_to_check.txt`.

```bash
nuqta read scans/ --out-dir text/                          # .txt per file, folders mirrored
nuqta read scans/ --out-dir md/ --mode markdown            # .md per file
nuqta read scans/ --out-dir text/ --server http://localhost:8000/v1   # many readers can share one vLLM server
```

### Quranic verses in line mode

Read one line at a time (`--format hocr`, `read_lines`), a verse can come back in mushaf (Uthmani) spelling that the
book does not print (ٱ for ا, small high letters, ۞ for a printed `*`); whole-page reading keeps the page's script.
For books that print verses in ordinary script, add `--ordinary-script` (`ordinary_script=True`). Leave it off for
books printed in Uthmani script.

### Through a server (no torch in your app)

Run the model once in a server and read from anywhere with the light client. The library sends the settings the model
was measured with (temperature 0, no repetition penalty, thinking off) and warns when a server overrides them.

```bash
# llama.cpp (GGUF, CPU or GPU)
llama-server -hf SalahALHaismawi/Nuqta-Arabic-OCR-0.8B-GGUF:Q4_K_M -c 16384 --jinja --port 8080
nuqta read page.jpg --server http://localhost:8080/v1

# Ollama (pulls the GGUF from Hugging Face on first use)
nuqta read page.jpg --server http://localhost:11434

# vLLM
vllm serve SalahALHaismawi/Nuqta-Arabic-OCR-0.8B --max-model-len 16384
nuqta read page.jpg --server http://localhost:8000/v1
```

```python
ocr = OCR("nuqta-0.8b", base_url="http://localhost:8080/v1")   # any OpenAI-compatible server
ocr = OCR("nuqta-4b", base_url="http://localhost:11434")        # Ollama (native API, so its repeat penalty is off)
print(ocr.read("page.jpg").text, ocr.warnings)
```

## Modes

| mode | output |
|---|---|
| `as-written` (default) | the text exactly as printed, tashkeel only where it is printed |
| `bare` | the text without any tashkeel |
| `markdown` | headings, paragraphs, lists and tables (HTML) in reading order |
| `id` | `markdown` reading + structured fields: passport / visa / ID-card MRZ with ICAO check digits; Egyptian national ID fields cross-checked against the national number |

## Line layout and hOCR

Line-level boxes enable searchable PDFs and hOCR. Install the optional
image-processing extras, then call `read_lines`:

```bash
pip install "nuqta-ocr[layout]"
nuqta read page.jpg --format hocr > page.hocr
```

```python
from nuqta import OCR, read_lines, to_hocr

ocr = OCR("nuqta-0.8b")
result = read_lines(ocr, ["page.jpg"])[0]
for line in result.pages[0].lines:
    print(line.bbox, line.text)
open("page.hocr", "w", encoding="utf-8").write(to_hocr(result))
```

The page is binarized (Otsu), lightly deskewed, and split into lines with a
horizontal projection profile; each line is cropped with a margin for
diacritics and read through the normal `OCR.read_many` API. `LineResult.pages`
holds the text, the boxes in the original image, and the page geometry needed
by hOCR. The core `OCR` class and its default output are unchanged.

Limits: single-column pages; word-level boxes are not predicted yet, so each
line is one `ocrx_word`; and Markdown and ID modes need the whole page and are
not supported by `read_lines`.

Speed and accuracy, measured on 67 single-column pages with ground truth (0.8B,
vLLM, RTX 5090 Laptop GPU): line mode reads about 1.7 points fewer words right
than a full-page read (95.3% vs 97.0%, tashkeel ignored; 84.8% vs 85.0% with
exact tashkeel), because each line is read without the rest of the page. On a
GPU it is faster for a single page (median 0.8 s vs 3.5 s), since all lines of
a page are batched together. For many pages at once a full-page read is faster
(67 pages: 41 s vs 56 s), because lines are batched one page at a time. On CPU
line mode is about the same speed as a full-page read.

## Use from Claude, Cursor and other MCP clients

`pip install "nuqta-ocr[mcp,torch]"` adds `nuqta-mcp`, an MCP server with one tool, `read_document(path, mode, pages)`,
that reads an image or PDF on your computer in any of the modes above. The model loads on the first call (allow
a minute) and stays loaded. Set `NUQTA_MODEL=nuqta-4b` (or pass `--model nuqta-4b`) for the larger model.

Claude Code:

```bash
claude mcp add nuqta -- nuqta-mcp
```

Claude Desktop (`claude_desktop_config.json`) and Cursor (`~/.cursor/mcp.json`) use the same block:

```json
{
  "mcpServers": {
    "nuqta": { "command": "nuqta-mcp", "env": { "NUQTA_MODEL": "nuqta-0.8b" } }
  }
}
```

If the client cannot find `nuqta-mcp`, give its full path (`which nuqta-mcp`), or use
`"command": "uvx", "args": ["--from", "nuqta-ocr[mcp,torch]", "nuqta-mcp"]`. To use a model already running in
llama-server, vLLM or Ollama instead, install `nuqta-ocr[mcp]` and add `"--server", "http://localhost:8080/v1"`.

## What the library does for you

- **Page rule:** full pages are shown to the model at its training resolution (2.4 MP); word, line and card crops keep their size. Small page renders (e.g. 72-dpi PDF pages) otherwise lose letters.
- **Loop guard:** a reading that repeats itself (long spans, a short phrase 8+ times in a row, or a run of
  "1, 2, 3, ..." counting), or comes back empty from a page with ink on it, is retried: first at the page's native
  size, then with `fallback_model` if you set one. Repetition left after that is trimmed; `Page.looped`,
  `Page.empty` and `Page.failed` tell you, and the CLI lists failed pages on stderr.
- **Settings check:** the library always asks for greedy decoding, no repetition penalty and thinking off; with a
  server it warns (`ocr.warnings`) when the answer shows thinking or hits the token limit.
- **PDFs:** every page rendered at 200 dpi.
- **ID checks:** a failed check digit or an inconsistent national number is reported, never silently "fixed". Send those fields to a human.

## On phones and laptops, offline

- **Android and iPhone apps:** [`apps/`](apps) has two small apps that run the 0.8B entirely on the phone (CPU on
  Android, GPU on iPhone), with the first words in about 2 seconds. Build steps are in [apps/README.md](apps/README.md).
- **GGUF for llama.cpp, LM Studio, Ollama and other local apps:**
  [Nuqta-Arabic-OCR-0.8B-GGUF](https://huggingface.co/SalahALHaismawi/Nuqta-Arabic-OCR-0.8B-GGUF) (560 MB at 4-bit) and
  [Nuqta-Arabic-OCR-4B-GGUF](https://huggingface.co/SalahALHaismawi/Nuqta-Arabic-OCR-4B-GGUF) (2.9 GB). The files carry the reading
  settings (greedy decoding, thinking off, a minimum image size), so most apps read well without setup; the cards
  list the settings to check in apps that override them.
- **Ollama:** runs straight from Hugging Face; put the image path in the prompt.

  ```bash
  ollama run --think=false hf.co/SalahALHaismawi/Nuqta-Arabic-OCR-0.8B-GGUF:Q4_K_M \
    "Transcribe the Arabic text in this image exactly as written. Include only the diacritics (tashkeel) that are visible in the image. ./page.jpg"
  ```

  Use `Nuqta-Arabic-OCR-4B-GGUF:Q4_K_M` for the 4B. Over the API, send the image in `images` with `"think": false`.

## Built with Nuqta

Community projects that use Nuqta. To add yours, open a pull request.

- **[nuqta-ocr-gui](https://github.com/hadi4172/nuqta-ocr-gui)** by [@hadi4172](https://github.com/hadi4172): a
  gImageReader-style Windows desktop app that OCRs PDFs and images with the GGUF builds through llama.cpp, on an NVIDIA
  GPU or the CPU. It reads pages, regions or page ranges and exports text or a searchable PDF. It can also read
  everything with 0.8B and re-read only the low-confidence pages with 4B. The 4B Q4_K_M fits on an 8 GB GPU.
- **[ocrmypdf-nuqta](https://github.com/AbdoSol1iman/ocrmypdf-nuqta)** by [@AbdoSol1iman](https://github.com/AbdoSol1iman):
  an early OCRmyPDF engine plugin that turns scanned Arabic PDFs into searchable PDFs with Nuqta's line layout and hOCR.
  Prototype: single-column pages, line-level boxes.
- **[HandwrittenInvoiceAI](https://github.com/OnlyAbdullh/HandwrittenInvoiceAI)** by [@OnlyAbdullh](https://github.com/OnlyAbdullh):
  an invoice-reading service with a llama.cpp backend that reads invoice cells with the 4B GGUF, tuned for 4 GB GPUs.
- **[Arabic Handwriting OCR Compare](https://huggingface.co/spaces/BloodyWolf143/warraq-arabic-htr)**: a Hugging Face
  Space that runs Nuqta 4B and Chandra OCR 2 side by side on handwritten lines and pages, with a Muharaf benchmark tab.

## Speed (0.8B, one 24 GB GPU)

| | vLLM | transformers + `[fast]` |
|---|---|---|
| text line | ~0.2 s | ~1 s |
| book page | ~3 s | ~3.5 s |
| markdown document page | ~3 s | ~6 s |

## Results

| | KITAB-Bench CER ↓ | Misraj-DocOCR MARS ↑ |
|---|---|---|
| **Nuqta-Arabic-OCR 4B** | **0.106** | **82.8** |
| **Nuqta-Arabic-OCR 0.8B** | **0.117** | 77.1 |
| Best other published result | 0.13 (Gemini-2.0-Flash) | 77.8 (Baseer v2, Misraj, Sept 2026) |

Recommended input size (what the library does). The 4B is first on both; the 0.8B is ahead of every other published
KITAB-Bench result and third on Misraj-DocOCR, just behind Baseer v2. Our Misraj-DocOCR scorer reproduces Misraj's own published
score for Qwen3-VL-8B to within a point (MARS 52.5 vs 51.8), and our exact predictions are in
[benchmarks/predictions](benchmarks/predictions/misraj_dococr) for anyone to re-score. Other models' figures are the ones published by
the KITAB-Bench authors and by Misraj ([Baseer paper](https://arxiv.org/abs/2509.18174),
[September 2026 results table](https://misraj.ai/en/blogs/baseer-arabic-document-ocr-vlm-misraj)).

Full tables, confidence intervals and disclosures are in the model cards; the full benchmarks are
[KITAB-Bench](https://github.com/mbzuai-oryx/KITAB-Bench) and [Misraj-DocOCR](https://huggingface.co/datasets/Misraj/Misraj-DocOCR).

## License

Code: Apache-2.0. Models: see their model cards.

## Contributors

Salah AlHaismawi · Mohamed Saleh Tulib · Ahmed ElSayed Mohamed Ibrahim
