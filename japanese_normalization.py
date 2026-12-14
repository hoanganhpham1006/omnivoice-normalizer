"""Selective Japanese pronunciation. Preserve the ordinary Japanese sentence.

Mecari sees context but can only replace an approved, contiguous source span.
Structure and validated financial fields take priority over pronunciation.
"""

from __future__ import annotations

import re
from datetime import date

import japanese_banking as bank
import mecari_runtime as runtime

_TERMS = {"NISA": "ニーサ", "ideco": "イデコ"}
# Do not guess the reading of an unqualified place or bank branch name.
_PLACE = {
    "東京": "ニホンバシ",
    "東京都中央区": "ニホンバシ",
    "大阪": "ニッポンバシ",
    "大阪市中央区": "ニッポンバシ",
    "大阪市浪速区": "ニッポンバシ",
}
_NUMBER = r"(?:[0-9]{1,3}(?:,[0-9]{3}){1,4}|[0-9]{1,15})"
_DECIMAL = _NUMBER + r"(?:\.[0-9]{1,8})?"
_SIGN = r"[+\-−]?"
_LEFT = r"(?<![0-9A-Za-z./~～\-−])(?<![0-9][:,])"
_RIGHT = r"(?![0-9A-Za-z]|[.,:/\-][0-9])"
_DATE = (
    r"(?:[12][0-9]{3}(?:/[0-9]{1,2}/[0-9]{1,2}|-[0-9]{1,2}-[0-9]{1,2}"
    r"|\.[0-9]{1,2}\.[0-9]{1,2}|年[0-9]{1,2}月[0-9]{1,2}日))"
)
_TARGET = (
    rf"{_LEFT}(?:{_DATE}|[0-9]{{1,2}}月[0-9]{{1,2}}日|(?<=毎月)[0-9]{{1,2}}日(?!間|かか|ほどかか|程度かか|ずつ|分|ごと)|"
    r"(?:[01]?[0-9]|2[0-3])時(?!間|代|点|給)(?:[0-5]?[0-9]分(?:間)?)?|"
    r"[0-9]{1,3}分(?:間)?(?!の[0-9一二三四五六七八九十]|率|割|類|岐|野|配|析)|"
    r"[0-9]{1,3}(?:件|軒|部)(?!品|屋|門|署|分|構)|第[0-9]{1,3}章|"
    r"[1-9]L?DK|[45]G|3D|F1|[1-9][0-9]M|M[1-9][0-9])"
    rf"{_RIGHT}"
)
# Leftmost match wins. ISO dates start before a potential trailing phone number.
_SCAN = re.compile(
    "|".join(
        f"(?P<{k}>{v})"
        for k, v in (
            ("tag", r"\[[^\[\]]*\]"),
            ("field", bank.FIELD_PATTERN),
            ("broken", r"\{\{|\}\}"),
            ("expiry", bank.EXPIRY_PATTERN),
            ("reference", bank.REFERENCE_PATTERN),
            ("identifier", bank.ID_PATTERN),
            ("term", r"(?<![a-zA-Z0-9])(?:NISA|(?i:ideco))(?![a-zA-Z0-9])"),
            ("place", r"(?P<city>" + "|".join(map(re.escape, _PLACE)) + r")(?P<link>の|・)?日本橋"),
            ("predict", _TARGET),
            ("phone", rf"(?<!\d){bank.PHONE.pattern}(?!\d)"),
            ("exchange", rf"{_LEFT}{_SIGN}{_DECIMAL}ドル{_SIGN}{_DECIMAL}円"),
            ("annual", rf"(?<![0-9一-龥])年{_SIGN}{_DECIMAL}%"),
            ("percent", rf"{_LEFT}{_SIGN}{_NUMBER}\.[0-9]{{1,8}}%"),
            ("money", rf"{_LEFT}{_SIGN}{_NUMBER}\.[0-9]{{1,8}}(?:円|ドル)"),
        )
    )
)
_KANA = re.compile(r"[ぁ-ゖァ-ヺー]+")
_HIRA = str.maketrans({i: i + 96 for i in range(0x3041, 0x3097)})


def _align(text, tokens):
    # The JS engine returns original surfaces, not JS UTF-16 indices. Rebuild
    # offsets against Python strings and reject merges, gaps or altered bytes.
    by_start = {}
    pos = 0
    for space, word, reading in tokens:
        if not word or not text.startswith(space + word, pos):
            return {}
        first = pos + len(space)
        pos = first + len(word)
        by_start[first] = (pos, reading)
    if text[pos:].strip():
        return {}
    return by_start


def _reading(tokens, start, end):
    pieces = []
    while start < end:
        if start not in tokens:
            return None
        start, y = tokens[start]
        if start > end or not _KANA.fullmatch(y):
            return None
        pieces.append(y)
    return "".join(pieces).translate(_HIRA) or None


def _prediction(raw, pronunciation):
    """Validate a prediction before inserting it. Resolve missed date boundaries."""
    if re.fullmatch(_DATE, raw):
        try:
            fallback = bank.calendar_date(raw)
        except bank.InvalidJapaneseField:
            return None
        first_day = int(re.findall("[0-9]+", raw)[-1]) == 1
        if (
            pronunciation
            and re.fullmatch(r".+ネン.+ガツ.+", pronunciation)
            and (not first_day or pronunciation.endswith("ツイタチ"))
        ):
            return pronunciation
        return fallback
    if raw.endswith("日"):
        nums = list(map(int, re.findall("[0-9]+", raw)))
        day = nums[-1]
        month = nums[0] if len(nums) == 2 else 1
        try:
            date(2000, month, day)
        except ValueError:
            return None
        if pronunciation and (day != 1 or pronunciation.endswith("ツイタチ")):
            return pronunciation
        fallback = bank.month_day(month, day)
        return fallback if len(nums) == 2 else fallback.removeprefix("イチガツ")
    if raw in ("10分", "10分間"):
        if not pronunciation or "ブン" in pronunciation:
            return "ジュップン" + ("カン" if raw.endswith("間") else "")
        return pronunciation
    if "分" in raw and pronunciation and "ブン" in pronunciation:
        return None
    return pronunciation


def _fixed(m):
    kind, raw = m.lastgroup, m[0]
    if kind == "field":
        return bank.field(m["kind"], m["value"])
    if kind == "broken":
        raise bank.InvalidJapaneseField()
    if kind == "reference":
        return m["ref_label"] + bank.digits(m["ref_body"], letters=True)
    if kind == "identifier":
        label, body = m["id_label"], m["id_body"]
        if bank.PHONE.fullmatch(body) and len(re.sub(r"\D", "", body)) in (10, 11):
            return m[0]
        if re.match(r"(?:下|末尾)[0-9]+桁", label):
            label = re.sub(r"[0-9]+桁", lambda x: bank.cardinal(int(x[0][:-1])) + "ケタ", label)
        return label + bank.digits(body)
    if kind == "expiry":
        return m["exp_label"] + bank.expiry(m["exp_body"])
    if kind == "place":
        return m["city"] + (m["link"] or "") + _PLACE[m["city"]]
    if kind == "term":
        return _TERMS["NISA" if raw == "NISA" else "ideco"]
    if kind == "annual":
        return bank.field("annual_rate", raw[1:-1])
    if kind == "percent":
        return bank.field("rate", raw[:-1])
    if kind == "money":
        return bank.field("jpy", raw[:-1]) if raw.endswith("円") else bank.field("usd", raw[:-2])
    if kind == "exchange":
        dollars, yen = raw[:-1].split("ドル")
        return bank.field("usd", dollars) + "、" + bank.field("jpy", yen)
    return None


# Plain Japanese around protected fields needs no second FST pass. Keep
# digits, symbols, width variants and units on the existing path.
_PLAIN = re.compile(r"[ぁ-ゖァ-ヺー一-龥々、。！？\s]+")


def normalize(text, legacy, analyze):
    """Apply safe fields first. Keep legacy behavior outside selected spans."""
    shadow = text.translate(bank.WIDTH)
    changes = []
    deferred = []
    for m in _SCAN.finditer(shadow):
        if m.lastgroup == "predict":
            deferred.append(m)
        elif m.lastgroup in ("phone", "tag"):
            changes.append((m.start(), m.end(), text[m.start() : m.end()]))
        else:
            changes.append((m.start(), m.end(), _fixed(m)))
    if deferred:
        # Keep tags and bank identifiers out of model input without shifting
        # any offsets. Bound model work on unusually long text.
        tokens = {}
        if len(text) <= runtime.MAX_INPUT:
            context = list(shadow)
            for lo, hi, _ in changes:
                context[lo:hi] = " " * (hi - lo)
            ctx = "".join(context)
            prediction = analyze(ctx)
            if prediction:
                tokens = _align(ctx, prediction)
        for m in deferred:
            y = _prediction(m[0], _reading(tokens, m.start(), m.end()))
            if y:
                # Separate the adjacent ツ sounds. On matched takes the
                # unbroken マイツキツイタチ could lose a syllable.
                if m[0] in ("1日", "01日") and y == "ツイタチ":
                    y = "、" + y
                changes.append((m.start(), m.end(), y))
    if not changes:
        return legacy(text)

    def remaining(s):
        return s if _PLAIN.fullmatch(s) else legacy(s)

    chunks = []
    pos = 0
    for lo, hi, y in sorted(changes):
        if pos < lo:
            chunks.append(remaining(text[pos:lo]))
        chunks.append(y)
        pos = hi
    if pos < len(text):
        chunks.append(remaining(text[pos:]))
    return "".join(chunks)
