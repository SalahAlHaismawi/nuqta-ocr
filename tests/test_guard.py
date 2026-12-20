"""Loop rules, the retry ladder and the server backends (no model, no network: a fake backend and a local server)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from PIL import Image, ImageDraw

from nuqta import OCR, looped, trim_loops
from nuqta.backends import OllamaBackend, OpenAIBackend, make_backend
from nuqta.ocr import has_ink
from nuqta.text import _phrase_cuts

SENT = "قال الشيخ رحمه الله في كتابه"


# -- loop rules ---------------------------------------------------------------------------------------------------
def test_short_phrase_repeated_is_cut_to_one_copy():
    text = SENT + " " + "والله أعلم " * 12 + "ثم قال"
    assert looped(text)
    assert trim_loops(text) == SENT + " والله أعلم ثم قال"
    assert looped("نص " + "كلمة " * 9)  # one word, far below the 200-character rule


def test_real_repeats_are_not_loops():
    assert not looped("الله أكبر الله أكبر الله أكبر الله أكبر لا إله إلا الله")  # 4 repeats
    assert not looped("| نعم | نعم | نعم | نعم | نعم | نعم | نعم | نعم | نعم |")  # table cells
    assert not looped("<td>0</td> " * 12)
    assert not looped("0 0 0 0 0 0 0 0 0 0 0 0")  # zeros row: no letters
    form = "\n".join(["الاسم: .......... التوقيع: .........."] * 9)  # one row per line: a sign-in sheet
    assert _phrase_cuts(form) == []  # the phrase rule stays within a line


def test_counting_run_is_cut_and_short_lists_stay():
    count = SENT + " " + "، ".join(str(n) for n in range(1, 80))
    assert looped(count)
    assert trim_loops(count) == SENT + " 1، 2، 3"
    arabic = "الأرقام: " + " ".join("٠١٢٣٤٥٦٧٨٩"[n // 10] + "٠١٢٣٤٥٦٧٨٩"[n % 10] for n in range(10, 60))
    assert looped(arabic)
    numbered = "\n".join(f"{n}. بند" for n in range(1, 60))  # a numbered list has words between the numbers
    assert not looped(numbered) and trim_loops(numbered) == numbered


# -- retry ladder ---------------------------------------------------------------------------------------------------
class FakeBackend:
    def __init__(self, answers):
        self.answers, self.calls, self.warnings = answers, [], []

    def generate(self, items, max_new_tokens=0):
        out = []
        for im, _ in items:
            self.calls.append(im.size)
            out.append(self.answers.pop(0))
        return out


def _ocr(answers, fallback=None):
    ocr = OCR.__new__(OCR)
    ocr.backend, ocr.enlarge_pages, ocr._fallback, ocr._checker = FakeBackend(answers), True, fallback, None
    return ocr


def _page(ink=True):
    im = Image.new("RGB", (612, 792), "white")  # small page: enlarged first, so the native size is a new input
    if ink:
        ImageDraw.Draw(im).rectangle((100, 100, 500, 140), fill="black")
    return im


LOOP = SENT + " " + "كلمة " * 30


def test_good_page_is_read_once():
    ocr = _ocr([SENT])
    p = ocr.read(_page()).pages[0]
    assert p.text == SENT and not (p.fallback or p.failed) and len(ocr.backend.calls) == 1


def test_loop_is_reread_at_native_size():
    ocr = _ocr([LOOP, SENT])
    p = ocr.read(_page()).pages[0]
    assert p.text == SENT and p.fallback and not p.failed
    assert ocr.backend.calls[1] == (612, 792)


def test_empty_reading_of_an_inked_page_is_retried_but_a_blank_page_is_fine():
    ocr = _ocr(["", SENT])
    assert ocr.read(_page()).pages[0].fallback
    ocr = _ocr([""])
    p = ocr.read(_page(ink=False)).pages[0]
    assert p.text == "" and not p.failed and len(ocr.backend.calls) == 1
    assert has_ink(_page()) and not has_ink(_page(ink=False))


def test_fallback_model_then_failed():
    big = _ocr([SENT])
    ocr = _ocr([LOOP, LOOP], fallback=big)
    p = ocr.read(_page()).pages[0]
    assert p.text == SENT and p.escalated and not p.failed
    ocr = _ocr([LOOP, LOOP], fallback=_ocr([LOOP]))
    p = ocr.read(_page()).pages[0]
    assert p.failed and p.looped and not looped(p.text)
    ocr = _ocr(["", ""])
    p = ocr.read(_page()).pages[0]
    assert p.failed and p.empty


# -- server backends ----------------------------------------------------------------------------------------------
class _Handler(BaseHTTPRequestHandler):
    reply: dict = {}
    seen: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Handler.seen.append((self.path, body, self.headers.get("Authorization")))
        data = json.dumps(_Handler.reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    _Handler.seen = []
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_openai_backend_sends_the_measured_settings(server):
    _Handler.reply = {"choices": [{"message": {"content": SENT}, "finish_reason": "stop"}]}
    ocr = OCR("nuqta-0.8b", base_url=server + "/v1", api_key="k")
    assert isinstance(ocr.backend, OpenAIBackend)
    assert ocr.read(_page()).text == SENT and ocr.warnings == []
    path, body, auth = _Handler.seen[0]
    assert path == "/v1/chat/completions" and auth == "Bearer k"
    assert body["model"] == "SalahALHaismawi/Nuqta-Arabic-OCR-0.8B"
    assert body["temperature"] == 0 and body["repeat_penalty"] == 1 and body["repetition_penalty"] == 1
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    content = body["messages"][0]["content"]
    assert content[0]["type"] == "image_url" and content[0]["image_url"]["url"].startswith("data:image/png;base64,")


def test_openai_backend_warns_about_thinking_and_strips_it(server):
    _Handler.reply = {"choices": [{"message": {"content": "<think>hmm</think>" + SENT}, "finish_reason": "stop"}]}
    ocr = OCR("nuqta-0.8b", base_url=server + "/v1")
    with pytest.warns(RuntimeWarning, match="thinking"):
        assert ocr.read(_page()).text == SENT
    assert len(ocr.warnings) == 1


def test_ollama_backend_uses_native_api_and_gguf_name(server):
    _Handler.reply = {"message": {"content": SENT}, "done_reason": "stop"}
    b = make_backend("m", "ollama", base_url=server)
    assert isinstance(b, OllamaBackend)
    ocr = OCR("nuqta-4b", backend="ollama", base_url=server)
    assert ocr.read(_page()).text == SENT
    path, body, _ = _Handler.seen[-1]
    assert path == "/api/chat" and body["think"] is False
    assert body["model"] == "hf.co/SalahALHaismawi/Nuqta-Arabic-OCR-4B-GGUF:Q4_K_M"
    assert body["options"]["repeat_penalty"] == 1 and body["options"]["temperature"] == 0
    assert len(body["messages"][0]["images"]) == 1


def test_server_batches_keep_order(server):
    _Handler.reply = {"choices": [{"message": {"content": SENT}, "finish_reason": "stop"}]}
    ocr = OCR("nuqta-0.8b", base_url=server + "/v1")
    res = ocr.read_many([_page(), _page(), _page()])
    assert [r.text for r in res] == [SENT] * 3


def test_backend_errors():
    with pytest.raises(ValueError, match="base_url"):
        make_backend("m", "openai")
    with pytest.raises(ValueError, match="only for"):
        make_backend("m", "transformers", base_url="http://x")


# -- region, ordinary script, number check, batch -------------------------------------------------------------------
from nuqta.cli import main as cli_main  # noqa: E402
from nuqta.ocr import crop_region  # noqa: E402
from nuqta.text import number_disagreements, numbers, to_ordinary_script  # noqa: E402


def test_region_in_pixels_and_fractions():
    im = Image.new("RGB", (1000, 2000), "white")
    assert crop_region(im, (0, 0, 500, 100)).size == (500, 100)
    assert crop_region(im, (0, 0, 1, 0.5)).size == (1000, 1000)
    with pytest.raises(ValueError):
        crop_region(im, (900, 1900, 2000, 3000)[:2] + (905, 1905))
    ocr = _ocr([SENT])
    ocr.read(_page(), region=(0.0, 0.0, 1.0, 0.25))
    assert ocr.backend.calls[0][1] < ocr.backend.calls[0][0]  # a wide strip, not the page


def test_ordinary_script():
    mushaf = "ٱلنَّاسَ عَلَىٰ صِرَٰطٍ مُّسْتَقِيمٍۢ ۞ بِهِۦ"
    assert to_ordinary_script(mushaf) == "النَّاسَ عَلَى صِرَاطٍ مُّسْتَقِيمٍ * بِهِ"
    plain = "هٰذا كتابٌ عَلَى المكتب"  # ordinary text, dagger alef included, is unchanged
    assert to_ordinary_script(plain) == plain
    ocr = _ocr(["ٱلْحَمْدُ لِلَّهِ"])
    assert ocr.read(_page(), ordinary_script=True).text == "الْحَمْدُ لِلَّهِ"


def test_ordinary_script_rasm_spelling():
    # Tanzil Uthmani text unless marked, at the verse noted; the right side is the ordinary (imla'i) spelling
    cases = {
        "ٱلْحَمْدُ لِلَّهِ رَبِّ": "الْحَمْدُ لِلَّهِ رَبِّ",  # 1:2
        "وَيُقِيمُونَ ٱلصَّلَوٰةَ": "وَيُقِيمُونَ الصَّلَاةَ",  # 2:3
        "وَبِٱلْءَاخِرَةِ هُمْ يُوقِنُونَ": "وَبِالْآخِرَةِ هُمْ يُوقِنُونَ",  # 2:4
        "وَإِذِ ٱبْتَلَىٰٓ إِبْرَٰهِۦمَ رَبُّهُۥ": "وَإِذِ ابْتَلَى إِبْرَاهِيمَ رَبُّهُ",  # 2:124
        "يَسْـَٔلُونَكَ عَنِ": "يَسْأَلُونَكَ عَنِ",  # 2:189
        "قُلْ أَرَءَيْتُمْ إِنْ أَخَذَ ٱللَّهُ": "قُلْ أَرَأَيْتُمْ إِنْ أَخَذَ اللَّهُ",  # 6:46
        "يَٰٓأَيُّهَا ٱلنَّاسُ ٱعْبُدُوا۟": "يَا أَيُّهَا النَّاسُ اعْبُدُوا",  # 2:21
        "يَٰبَنِىٓ إِسْرَٰٓءِيلَ ٱذْكُرُوا۟": "يَا بَنِي إِسْرَائِيلَ اذْكُرُوا",  # 2:40
        "ٱلنَّبِيِّۦنَ بِغَيْرِ ٱلْحَقِّ": "النَّبِيِّينَ بِغَيْرِ الْحَقِّ",  # 2:61
        "ذَٰلِكَ ٱلۡكِتَٰبُ لَا": "ذَٰلِكَ الْكِتَابُ لَا",  # 2:2 (KFGQPC)
        "وَٱلۡأَرۡضِ وَٱخۡتِلَٰفِ ٱلَّيۡلِ وَٱلنَّهَارِ": "وَالْأَرْضِ وَاخْتِلَافِ اللَّيْلِ وَالنَّهَارِ",  # 2:164 (KFGQPC)
    }
    for mushaf, ordinary in cases.items():
        assert to_ordinary_script(mushaf) == ordinary
    # a hamza with a long a already in ordinary spelling stays آ
    assert to_ordinary_script("ٱلَّذِينَ آمَنُوا") == "الَّذِينَ آمَنُوا"


def test_number_check():
    assert numbers("المبلغ ١٢٬٥٠٠ ريال في 2024/03/01") == ["12٬500", "2024/03/01"]
    assert number_disagreements("رقم 123 و 456", "رقم 128 و 456") == [("123", "128")]
    assert number_disagreements("رقم 123", "رقم 123") == []
    ocr = _ocr(["المبلغ 1250 ريال", "بلا أرقام"], )
    ocr._checker = _ocr(["المبلغ 1280 ريال"])
    a, b = ocr.read_many([_page(), _page()])
    assert a.pages[0].numbers_disagree == [("1250", "1280")] and b.pages[0].numbers_disagree == []
    assert len(ocr._checker.backend.calls) == 1  # pages without numbers are not re-read


def test_batch_out_dir_resumes(tmp_path, monkeypatch, capsys):
    src = tmp_path / "in" / "sub"
    src.mkdir(parents=True)
    for name in ("a.png", "b.png"):
        _page().save(src / name)
    (src / "notes.txt").write_text("x")
    calls = []

    def fake_init(self, *args, **kw):
        self.backend, self.enlarge_pages, self._fallback, self._checker = FakeBackend([SENT] * 10), True, None, None

    monkeypatch.setattr("nuqta.ocr.OCR.__init__", fake_init)
    out = tmp_path / "out"
    cli_main(["read", str(tmp_path / "in"), "--out-dir", str(out)])
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*")) == ["sub", "sub/a.txt", "sub/b.txt"]
    assert (out / "sub" / "a.txt").read_text(encoding="utf-8") == SENT + "\n"
    (out / "sub" / "b.txt").unlink()
    cli_main(["read", str(tmp_path / "in"), "--out-dir", str(out)])
    assert "1 read, 1 already done" in capsys.readouterr().err


def test_counting_sequence_ignores_non_decimal_digits():
    from nuqta.text import counting_sequence
    assert counting_sequence("① ② ③ ¹ ² ³ بند") is False  # isdigit() but not int()-able: must not crash
    assert counting_sequence(" ".join(str(i) for i in range(1, 50)), min_run=40) is True


def _server(handler_cls):
    import threading
    from http.server import HTTPServer

    srv = HTTPServer(("127.0.0.1", 0), handler_cls)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def test_http_retries_busy_server(monkeypatch):
    import json
    from http.server import BaseHTTPRequestHandler

    from nuqta import backends

    calls = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            calls.append(1)
            self.rfile.read(int(self.headers["Content-Length"]))
            code, body = (503, b"busy") if len(calls) < 3 else (200, json.dumps({"ok": 1}).encode())
            self.send_response(code)
            self.end_headers()
            self.wfile.write(body)

    monkeypatch.setattr(backends, "RETRY_WAIT", 0.01)
    srv, url = _server(H)
    try:
        assert backends.OpenAIBackend("m", url)._post("/x", {}) == {"ok": 1}
        assert len(calls) == 3
    finally:
        srv.shutdown()


def test_http_no_retry_on_client_error():
    from http.server import BaseHTTPRequestHandler

    import pytest

    from nuqta import backends

    calls = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            calls.append(1)
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(404)
            self.end_headers()

    srv, url = _server(H)
    try:
        with pytest.raises(RuntimeError, match="HTTP 404"):
            backends.OpenAIBackend("m", url)._post("/x", {})
        assert len(calls) == 1
    finally:
        srv.shutdown()


def test_ollama_detected_on_any_port():
    from http.server import BaseHTTPRequestHandler

    from nuqta.backends import OllamaBackend, OpenAIBackend, is_ollama
    from nuqta.ocr import OCR

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(200 if self.path == "/api/version" else 404)
            self.end_headers()
            self.wfile.write(b'{"version": "0.9.0"}')

    srv, url = _server(H)
    try:
        assert is_ollama(url) and not is_ollama(url + "/v1")
        ocr = OCR("0.8b", base_url=url)  # short name + auto backend on a non-default port
        assert isinstance(ocr.backend, OllamaBackend)
        assert ocr.backend.model == "hf.co/SalahALHaismawi/Nuqta-Arabic-OCR-0.8B-GGUF:Q4_K_M"
        assert isinstance(OCR("4b", base_url=url + "/v1").backend, OpenAIBackend)
    finally:
        srv.shutdown()


def test_short_model_names():
    from nuqta.ocr import OCR

    assert OCR("0.8b", backend="ollama", base_url="http://x:1").backend.model.endswith("0.8B-GGUF:Q4_K_M")
    assert OCR("4B", backend="openai", base_url="http://x:1/v1").backend.model == "SalahALHaismawi/Nuqta-Arabic-OCR-4B"


def test_number_separators_in_arabic_form_agree():
    from nuqta.text import number_disagreements

    assert number_disagreements("السعر ١٢٫٥ و ١٬٠٠٠", "السعر 12.5 و 1,000") == []
    assert number_disagreements("12.5", "125") == [("12.5", "125")]  # a lost separator still counts


def test_out_dir_names_never_collide():
    from pathlib import Path

    from nuqta.cli import _dest_names

    rels = [Path("scan.pdf"), Path("scan.jpg"), Path("a/x.png"), Path("b/x.png"), Path("x.png"), Path("x.jpg"),
            Path("solo.png")]
    names = _dest_names(rels, ".txt")
    assert len(set(names)) == len(names)
    assert names[0] == Path("scan.pdf.txt") and names[1] == Path("scan.jpg.txt") and names[-1] == Path("solo.txt")
    assert _dest_names([Path("p.png"), Path("p.png")], ".txt") == [Path("p.png.txt"), Path("p.png-2.txt")]
