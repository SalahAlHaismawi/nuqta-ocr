"""Output clean-up and loop detection."""
from __future__ import annotations

import re
import unicodedata

PROMPTS = {
    "as-written": "Transcribe the Arabic text in this image exactly as written. Include only the diacritics (tashkeel) "
                  "that are visible in the image.",
    "bare": "Transcribe the Arabic text in this image without any diacritics.",
    "markdown": "Convert this document to Markdown: headings, paragraphs, lists and tables in reading order. Include "
                "only the diacritics visible in the image.",
}
MODES = tuple(PROMPTS)

_THINK = re.compile(r"<think>.*?</think>", re.S)
_FENCE = re.compile(r"^```\w*\n?|\n?```$")
_CHAR_RUN = re.compile(r"([^\s<])\1{199,}")  # 200+ of one character: dotted / underlined form lines are shorter
_CYCLE = re.compile(r"(.{8,200}?)(?:\s*\1){2,}", re.S)
LOOP_CHARS = 200  # a reading that loses more than this to trim_loops counts as looped
END_REPEATS = 5  # a span repeated this often up to the very end of the output (cut off by the token limit) is a loop
RUNAWAY_REPEATS = 20  # a span repeated this often is a loop even mid-text; fewer repeats only count at the very end
LINE_REPEATS = 10  # a long line re-appearing this often is a loop (refrains and repeated table rows stay)
PHRASE_WORDS = 8  # a phrase of 1..PHRASE_WORDS words ...
PHRASE_REPEATS = 8  # ... repeated this often back to back on one line is a loop, however short
COUNT_MAX, COUNT_KEEP = 40, 3  # 40+ consecutive numbers "1, 2, 3, ..." with one separator: keep the first 3
_NUMBER = re.compile(r"[0-9٠-٩۰-۹]{1,9}")
_WORD = re.compile(r"[^\s]+")
_DIGIT_VALUE = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def clean(text: str) -> str:
    text = _THINK.sub("", text or "")
    return _FENCE.sub("", text.strip()).strip()


def _counting_cuts(text: str) -> list[tuple[int, int]]:
    """Spans to delete from runs of COUNT_MAX+ consecutive numbers joined by the same short separator without letters
    (a numbered list "1. item 2. item ..." has words between its numbers and stays)."""
    cuts, run, sep = [], [], None

    def close():
        if len(run) >= COUNT_MAX:
            cuts.append((run[COUNT_KEEP - 1].end(), run[-1].end()))

    for m in _NUMBER.finditer(text):
        if run:
            gap = text[run[-1].end():m.start()]
            value, last = int(m.group().translate(_DIGIT_VALUE)), int(run[-1].group().translate(_DIGIT_VALUE))
            if (value == last + 1 and 0 < len(gap) <= 6 and not any(ch.isalpha() for ch in gap)
                    and (sep is None or gap == sep)):
                run.append(m)
                sep = gap
                continue
            close()
        run, sep = [m], None
    close()
    return cuts


def _phrase_cuts(text: str) -> list[tuple[int, int]]:
    """Spans to delete from a phrase of 1..PHRASE_WORDS words repeated PHRASE_REPEATS+ times back to back on one
    line (keeps one copy). Units without a letter (numbers, dots, table pipes) and table cells are left alone."""
    cuts = []
    offset = 0
    for line in text.split("\n"):
        toks = list(_WORD.finditer(line))
        words = [t.group() for t in toks]
        i, n = 0, len(words)
        while i < n:
            hit = None
            for k in range(1, PHRASE_WORDS + 1):
                if i + k * PHRASE_REPEATS > n:
                    break
                unit = words[i:i + k]
                if not any(ch.isalpha() for w in unit for ch in w) or any("|" in w or "<" in w for w in unit):
                    continue
                r = 1
                while words[i + r * k:i + (r + 1) * k] == unit:
                    r += 1
                if r >= PHRASE_REPEATS:
                    hit = (k, r)
                    break
            if hit:
                k, r = hit
                cuts.append((offset + toks[i + k - 1].end(), offset + toks[i + r * k - 1].end()))
                i += r * k
            else:
                i += 1
        offset += len(line) + 1
    return cuts


def _cut(text: str, cuts: list[tuple[int, int]]) -> str:
    for a, b in sorted(cuts, reverse=True):
        text = text[:a] + text[b:]
    return text


def trim_loops(text: str) -> str:
    """Remove runaway repetition only. Genuine repeats stay: identical table rows, dotted form lines, refrains and MRZ
    filler («<<<<»). A runaway is a span repeated back to back that either runs on to the end of the output (where
    generation was cut off) END_REPEATS+ times or repeats RUNAWAY_REPEATS+ times anywhere; it keeps one copy. A run of 200+ identical characters
    keeps one, a run of COUNT_MAX+ consecutive numbers ("1, 2, 3, ...") keeps its first COUNT_KEEP, a short phrase
    (1-8 words) repeated PHRASE_REPEATS+ times on one line keeps one copy, and a long line (>= 40 chars) that appears
    LINE_REPEATS+ times is kept only at its first occurrence."""
    text = _CHAR_RUN.sub(r"\1", text)
    text = _cut(text, _counting_cuts(text))
    text = _cut(text, _phrase_cuts(text))

    def cut(m):
        unit = m.group(1)
        if not unit.replace("<", "").strip():  # MRZ filler
            return m.group(0)
        reps = len(m.group(0)) / max(len(unit), 1)
        at_end = m.end() >= len(m.string.rstrip()) - 1
        return unit if ((at_end and reps >= END_REPEATS) or reps >= RUNAWAY_REPEATS) else m.group(0)

    prev = None
    while prev != text:
        prev = text
        text = _CYCLE.sub(cut, text)
    lines = text.split("\n")
    keys = [re.sub(r"\s+", " ", line).strip() for line in lines]
    count = {}
    for k in keys:
        count[k] = count.get(k, 0) + 1
    seen, out = set(), []
    for line, k in zip(lines, keys):
        if len(k) >= 40 and count[k] >= LINE_REPEATS and k in seen:
            continue
        seen.add(k)
        out.append(line)
    return "\n".join(out)


def looped(text: str) -> bool:
    """True when the reading ran away: trim_loops removes more than LOOP_CHARS, or it holds a counting run or a short
    phrase repeated PHRASE_REPEATS+ times (both can be shorter than LOOP_CHARS)."""
    return (len(text) - len(trim_loops(text)) > LOOP_CHARS or bool(_counting_cuts(text))
            or bool(_phrase_cuts(_CHAR_RUN.sub(r"\1", text))))


# --- ordinary script ---------------------------------------------------------------------------------------------------
# On a single line crop of a Quranic verse the model sometimes writes mushaf (Uthmani) spelling the page does not print:
# alef wasla, small high letters, rub el hizb for the printed star. Full-page readings keep the page's own script.
# to_ordinary_script maps that spelling to ordinary (imla'i) spelling. Opt-in: books that print verses in Uthmani script
# need it left alone.
_UTHMANI_DROP = dict.fromkeys(map(ord, "\u06D6\u06D7\u06D8\u06D9\u06DA\u06DB\u06DC\u06DD\u06DF\u06E0\u06E2\u06E3\u06E4"
                                      "\u06E5\u06E6\u06E7\u06E8\u06EA\u06EB\u06EC\u06ED"))
UTHMANI_MARKS = set(chr(c) for c in _UTHMANI_DROP) | {"\u0671", "\u06E1", "\u06DE"}

_M = "[\u064B-\u0652\u06D6-\u06ED]*"  # harakat and Quranic marks between letters
_NOT_AFTER_YEH = "".join(f"(?<![\u064A\u0649][\u064B-\u0652]{{{n}}})" for n in range(4))
# The rasm writes a long a as a small (dagger) alef; ordinary spelling writes a full alef except in a closed set of
# words: ذٰلك, هٰذا, هٰكذا, هٰؤلاء, أولٰئك, لٰكن, الرحمٰن, إلٰه. Matched on the word's letters, dagger kept.
_DAGGER_KEPT = re.compile("ذٰلك|هٰذ|هٰكذ|هٰؤلا|أولٰئك|^[وف]?لٰكن|رحمٰن|إلٰه")
_OPEN_TANWEEN = str.maketrans("\u08F0\u08F1\u08F2", "\u064B\u064C\u064D")
_LETTER = re.compile("[\u0621-\u064A\u0671\u0670]")
_ORDINARY = [
    # يٰٓأيها, يٰقوم, هٰٓأنتم: the call joined to its word is written apart
    (re.compile("(?<!\\S)([\u0648\u0641]\u064E?)?\u064A(\u064E?)\u0640?\u0670\u0653?"), "\\1\u064A\\2\u0627 "),
    (re.compile("(?<!\\S)\u0647(\u064E?)\u0640?\u0670\u0653?(?=\u0623)"), "\u0647\\1\u0627 "),
    # one lam written for the two of الليل and اللاتي
    (re.compile("(\u0671\u0644)(?=" + _M + "\u064A" + _M + "\u0644|" + _M + "\u0640?\u0670)"), "\\1\u0644"),
    # a tatweel only carries a small letter
    (re.compile("\u0640(?=" + _M + "[\u0670\u06E6\u06E7])"), ""),
    # a hamza on an alef carrying the madd sign is آ: الأَٓخرة -> الآخرة
    (re.compile("\u0623\u064E?\u0653"), "\u0622"),
    # the madd sign is a recitation mark: on an alef before a hamza, a doubled or silent letter or the end of the word
    # (جآء, إلّآ, الضّآلّين) it is a plain alef; anywhere else آ is a hamza with a long a and stays (آمنوا, الآخرة)
    (re.compile("(?<=\\S)\u0622(?=\\s|$|[\u0621\u0623-\u0626]|[\u0621-\u064A][\u064B-\u0650]?[\u0651\u0652\u06E1])"),
     "\u0627"),
    (re.compile("\u0653"), ""),
    # hamza with a long a: ءامنوا, القرءان, لءادم, بـٔايٰت -> آمنوا, القرآن, لآدم, بآيات (a yeh before it keeps its seat:
    # سيّـٔات -> سيئات; رءا at the end of a word is رأى, left alone)
    (re.compile(_NOT_AFTER_YEH + "\u0621\u064E?\u0627(?=\\S)"), "\u0622"),
    # a hamza on the line inside a word takes a seat: إسراءيل, يستهزءون, أرءيتم -> إسرائيل, يستهزئون, أرأيتم
    (re.compile("(?<=\\S)\u0621(?=\u0650" + _M + "[\u0621-\u064A])|(?<=\u0650)\u0621(?=\u064F" + _M + "[\u0621-\u064A])"),
     "\u0626"),
    (re.compile("(?<=[\u0621-\u0626\u0628-\u064A]\u064E)\u0621(?=\u064E[\u0621-\u0626\u0628-\u064A])"), "\u0623"),
    # a hamza on the line at the start of a word sits on an alef: ءأنتم, ءأنذرتهم
    (re.compile("(?<!\\S)\u0621(?=[\u064E\u064F])"), "\u0623"),
    (re.compile("(?<!\\S)\u0621(?=\u0650)"), "\u0625"),
    # a long a written with a waw (الصلوٰة, الزكوٰة, الربوٰا) or a yeh inside the word (التورىٰة)
    (re.compile("\u0648\u0670(?:\u0627\u06DF)?"), "\u0627"),
    (re.compile("\u0649\u0670(?=" + _M + "[\u0621-\u064A])"), "\u0627"),
    (re.compile("\u0649\u0670"), "\u0649"),
    # a small yeh inside a word, or after a yeh, is written: إبرٰهۦم, النبيّۧن, يحىۦ -> إبراهيم, النبيين, يحيي
    (re.compile("[\u06E6\u06E7](?=" + _M + "[\u0621-\u064A])|(?<=[\u064A\u0649]\u0650)\u06E6"), "\u064A"),
    # a final dotless yeh read as i (فى, الذى, إنّى, شىء) is a yeh
    (re.compile("(?<=\u0650)\u0649|(?<=\u0650\u0651)\u0649|\u0649(?=[\u064B-\u0652])"), "\u064A"),
]


_TATWEEL_HAMZA = re.compile("([\u0621-\u064A])(" + _M + ")\u0640(" + _M + ")\u0654(" + _M + ")(\u0627?)")


def _hamza_seat(m: re.Match) -> str:
    """A hamza the rasm writes on a tatweel (يسـٔلون, شيـٔا, بـٔايٰت) takes the seat ordinary spelling gives it: the
    strongest vowel of the hamza and the letter before it (kasra or a yeh -> ئ, damma -> ؤ, fatha -> أ), آ before a long
    a."""
    prev, prev_marks, own = m.group(1), m.group(2), m.group(3) + m.group(4)
    yeh_or_kasra = prev in "\u064A\u0649" or "\u0650" in prev_marks
    if m.group(5) and prev not in "\u064A\u0649":
        return prev + prev_marks + "\u0622" + own.replace("\u064E", "")
    if yeh_or_kasra or "\u0650" in own or "\u064D" in own:
        seat = "\u0626"
    elif "\u064F" in own or "\u064C" in own:
        seat = "\u0624"
    else:
        seat = "\u0623"
    return prev + prev_marks + seat + own + m.group(5)


def _dagger_alef(word: str) -> str:
    if "\u0670" not in word:
        return word
    letters = [(i, ch) for i, ch in enumerate(word) if _LETTER.match(ch)]
    skeleton = "".join(ch for _, ch in letters).replace("\u0671", "\u0627")
    kept = {m.start() + m.group().index("\u0670") for m in _DAGGER_KEPT.finditer(skeleton)}
    out = list(word)
    for k, (i, ch) in enumerate(letters):
        if ch == "\u0670" and k not in kept:
            out[i] = "\u0627"
    return "".join(out)


def to_ordinary_script(text: str) -> str:
    """Mushaf spelling -> ordinary spelling: alef wasla -> alef, dagger alef -> alef outside ذٰلك, هٰذا and the like,
    الصلوٰة -> الصلاة, إبرٰهۦم -> إبراهيم, ءامنوا -> آمنوا, يسـٔلون -> يسألون, فى -> في, يٰٓأيها -> يا أيها, the
    khah-head sukun -> sukun, rub el hizb -> "*", the madd sign, small high / low letters and pause marks removed. Text
    without these marks is returned unchanged."""
    if not any(ch in UTHMANI_MARKS or ch == "\u0670" for ch in text) and not _TATWEEL_HAMZA.search(text):
        return text
    # hamza written as a combining mark (ا + ٔ, as in KFGQPC text) is the letter أ; open tanween is plain tanween
    text = unicodedata.normalize("NFC", text).translate(_OPEN_TANWEEN)
    text = _TATWEEL_HAMZA.sub(_hamza_seat, text)
    for pattern, repl in _ORDINARY:
        text = pattern.sub(repl, text)
    text = re.sub("\\S+", lambda m: _dagger_alef(m.group()), text)
    text = text.replace("\u0671", "\u0627").replace("\u06E1", "\u0652")
    return text.replace("\u06DE", "*").translate(_UTHMANI_DROP)


# --- numbers -----------------------------------------------------------------------------------------------------------
_NUM_TOKEN = re.compile(r"[0-9٠-٩۰-۹]+(?:[.,٫٬/:\-][0-9٠-٩۰-۹]+)*")
_SEP_SAME = str.maketrans({"٫": ".", "٬": ","})


def numbers(text: str) -> list[str]:
    """The numbers in a reading, in order, with Arabic-Indic digits mapped to 0-9 (separators kept)."""
    return [m.group().translate(_DIGIT_VALUE) for m in _NUM_TOKEN.finditer(text)]


def number_disagreements(a: str, b: str) -> list[tuple[str, str]]:
    """Where two readings of the same page disagree on numbers: [(in a, in b), ...] ("" = missing on that side)."""
    from difflib import SequenceMatcher

    na, nb = numbers(a), numbers(b)
    # the same separator in Arabic or Latin form (٫ = . and ٬ = ,) is not a disagreement; a missing or extra one is
    sa, sb = [n.translate(_SEP_SAME) for n in na], [n.translate(_SEP_SAME) for n in nb]
    out = []
    for op, i1, i2, j1, j2 in SequenceMatcher(None, sa, sb, autojunk=False).get_opcodes():
        if op != "equal":
            out.append((" ".join(na[i1:i2]), " ".join(nb[j1:j2])))
    return out


# --- output validation -----------------------------------------------------------------
# The loop detector above removes repetition, but some degenerate readings are not repeats:
# a model that falls into a counting loop emits "1 2 3 4 ..." (or Arabic-Indic digits),
# which has no repeated substring and survives trim_loops.  Counting tables can also contain
# long ascending runs, so this only fires on a long run of *consecutive numeric tokens* with
# no words between them.
COUNTING_RUN = 10
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_TRIM = ".,;:،؛!?()[]{}<>«»\"'"


def counting_sequence(text: str, min_run: int = COUNTING_RUN) -> bool:
    """True for a long run of consecutive numbers with nothing between them (a common generation loop)."""
    run, previous = 0, None
    for token in text.translate(_DIGITS).split():
        token = token.strip(_TRIM)
        if not token:
            continue
        if token.isascii() and token.isdigit():  # isdigit alone accepts ①, ², ... which int() rejects
            number = int(token)
            run = run + 1 if previous is not None and number == previous + 1 else 1
            previous = number
            if run >= min_run:
                return True
        else:
            run, previous = 0, None
    return False


def validate_text(text: str) -> list[str]:
    """Return human-readable reasons a reading looks degenerate (empty when clean).

    This is a warning, not a correction: the caller decides whether to retry,
    reject the page or pass it to a human.
    """
    issues: list[str] = []
    if looped(text):
        issues.append("repeated output")
    if counting_sequence(text):
        issues.append("counting sequence")
    letters = "".join(ch for ch in text if ch.isalpha())
    if len(letters) >= 40:
        most = max(set(letters), key=letters.count)
        if letters.count(most) / len(letters) > 0.5:
            issues.append("one character dominates")
    return issues
