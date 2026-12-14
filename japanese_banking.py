"""Japanese spoken forms for typed bank fields and unambiguous labels.

Only expand the number at an inferred label. Explicit fields include their
unit. No error message embeds the source value.
"""

from __future__ import annotations

import re
from datetime import date


class InvalidJapaneseField(ValueError):
    def __init__(self):
        super().__init__("Invalid Japanese banking field")


# Preserve Python offsets while converting full-width ASCII and punctuation.
WIDTH = str.maketrans({chr(i + 0xFEE0): chr(i) for i in range(33, 127)})
DIGIT = ("ゼロ", "イチ", "ニ", "サン", "ヨン", "ゴ", "ロク", "ナナ", "ハチ", "キュー")
_FRACTION = ("ゼロ", "イチ", "ニー", "サン", "ヨン", "ゴー", "ロク", "ナナ", "ハチ", "キュー")
_LETTER = dict(
    zip(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        [
            "エー",
            "ビー",
            "シー",
            "ディー",
            "イー",
            "エフ",
            "ジー",
            "エイチ",
            "アイ",
            "ジェー",
            "ケー",
            "エル",
            "エム",
            "エヌ",
            "オー",
            "ピー",
            "キュー",
            "アール",
            "エス",
            "ティー",
            "ユー",
            "ブイ",
            "ダブリュー",
            "エックス",
            "ワイ",
            "ゼット",
        ],
    )
)
_MONTH = (
    "",
    "イチ",
    "ニ",
    "サン",
    "シ",
    "ゴ",
    "ロク",
    "シチ",
    "ハチ",
    "ク",
    "ジュー",
    "ジューイチ",
    "ジューニ",
)
_DAY = (
    "",
    "ツイタチ",
    "フツカ",
    "ミッカ",
    "ヨッカ",
    "イツカ",
    "ムイカ",
    "ナノカ",
    "ヨーカ",
    "ココノカ",
    "トーカ",
)
_IDENTIFIER = (
    r"(?:口座番号|登録口座の番号|預金口座の番号|ワンタイム(?:パスワード|コード)|"
    r"認証(?:番号|コード)|確認コード|セキュリティコード|暗証番号|カード番号|支店番号|店番号|郵便番号|"
    r"支店コード|お客様番号|受付番号|会員番号|照会番号|取引番号|(?:下|末尾)[0-9０-９]{1,2}桁|"
    r"(?<![A-Za-z])(?i:OTP|PIN|CVV|CVC)(?![A-Za-z]))"
)
_LINK = r"[ \t　]*(?:[はがのを][ \t　]*)?(?:[、:：=][ \t　]*)?"
_NUM = r"[0-9０-９]"
_ID_BODY = rf"{_NUM}(?:[ 　\-－]?{_NUM}){{0,31}}(?![0-9０-９A-Za-z]|[ 　\-－.,，．]{_NUM})"
_ID_LABEL = re.compile(_IDENTIFIER)
REFERENCE_PATTERN = (
    rf"(?P<ref_label>(?:受付|照会|取引|予約|参照|お客様|会員)番号{_LINK})"
    r"(?P<ref_body>(?=[A-Za-z0-9-]{0,31}[0-9])(?=[A-Za-z0-9-]{0,31}[A-Za-z])"
    r"[A-Za-z0-9](?:-?[A-Za-z0-9]){1,31})(?![A-Za-z0-9-])"
)
PHONE = re.compile(r"0[0-9]{1,4}[-−](?:[0-9]{1,4}[-−])?[0-9]{1,8}")
ID_PATTERN = rf"(?P<id_label>{_IDENTIFIER}{_LINK})(?P<id_body>{_ID_BODY})(?!桁|文字|円|回|日|分|件|%|％)"
EXPIRY_PATTERN = (
    rf"(?P<exp_label>(?:カードの?|クレジットカードの?)有効期限{_LINK})"
    rf"(?P<exp_body>{_NUM}{{2}}[/／]{_NUM}{{2}}(?:{_NUM}{{2}})?)(?![0-9０-９/／])"
)
FIELD_PATTERN = r"\{\{(?P<kind>[a-z_]{1,20}):(?P<value>[^{}\[\]\n]{1,128})\}\}"
# Protect identifiers even on the normalize=false path and for grouped card digits.
_PRIVATE = re.compile(
    r"\{\{|\}\}|(?:[0-9０-９][ \t　().－\-]?){6}|有効期限|口座|金利|残高|返済|振込|[0-9０-９](?:円|ドル|%|％)|予約番号|参照番号"
)


def sensitive(text: str) -> bool:
    # Fast path first, then handle mixed-width field names like ＯＴＰ.
    if _PRIVATE.search(text) or _ID_LABEL.search(text):
        return True
    if any("！" <= ch <= "～" for ch in text):
        narrow = text.translate(WIDTH)
        return bool(_PRIVATE.search(narrow) or _ID_LABEL.search(narrow))
    return False


def _narrow(value: str) -> str:
    return value.translate(WIDTH).replace("　", " ").strip().replace("−", "-")


def digits(value: str, *, letters=False, phone=False) -> str:
    s = _narrow(value)
    if not s.isascii():
        raise InvalidJapaneseField()
    s = s.upper()
    prefix = ""
    if phone and s.startswith("+"):
        s = s[1:]
        prefix = "プラス"
    alphabet = "0-9A-Z" if letters else "0-9"
    if not re.fullmatch(rf"[{alphabet}](?:[ \-]?[{alphabet}]){{0,31}}", s):
        raise InvalidJapaneseField()
    return prefix + "".join(DIGIT[int(c)] if c.isdigit() else _LETTER[c] for c in s if c not in " -")


def _four(n: int) -> str:
    a, rem = divmod(n, 1000)
    b, rem = divmod(rem, 100)
    c, d = divmod(rem, 10)
    return (
        ({1: "セン", 3: "サンゼン", 8: "ハッセン"}.get(a, DIGIT[a] + "セン") if a else "")
        + (
            {1: "ヒャク", 3: "サンビャク", 6: "ロッピャク", 8: "ハッピャク"}.get(b, DIGIT[b] + "ヒャク")
            if b
            else ""
        )
        + (("ジュー" if c == 1 else DIGIT[c] + "ジュー") if c else "")
        + (DIGIT[d] if d else "")
    )


def cardinal(n: int) -> str:
    if not 0 <= n < 10**16:
        raise InvalidJapaneseField()
    result = ""
    for suffix in ("", "マン", "オク", "チョー"):
        n, group = divmod(n, 10000)
        if group:
            word = _four(group)
            if suffix == "チョー":
                word = re.sub(r"(イチ|ハチ|ジュー)$", lambda m: m[1][:-1] + "ッ", word)
            result = word + suffix + result
    return result or DIGIT[0]


def quantity(value: str, unit="") -> str:
    s = _narrow(value)
    if not re.fullmatch(r"[+-]?(?:[0-9]{1,16}|[0-9]{1,3}(?:,[0-9]{3}){1,5})(?:\.[0-9]{1,8})?", s):
        raise InvalidJapaneseField()
    sign = {"-": "マイナス", "+": "プラス"}.get(s[0], "")
    whole, _, tail = s.lstrip("+-").replace(",", "").partition(".")
    word = cardinal(int(whole))
    if tail:
        word = re.sub(r"(イチ|ハチ|ジュー)$", lambda m: m[1][:-1] + "ッ", word)
        word += "テン" + "".join(_FRACTION[int(c)] for c in tail)
    elif unit == "パーセント" and word.endswith("ジュー"):
        word = word[:-1] + "ッ"
    return sign + word + unit


def month_day(m: int, d: int) -> str:
    if not 1 <= m <= 12 or not 1 <= d <= 31:
        raise InvalidJapaneseField()
    if d < 11:
        day = _DAY[d]
    elif d == 20:
        day = "ハツカ"
    elif d in (14, 24):
        day = cardinal(d - 4) + "ヨッカ"
    elif d in (19, 29):
        day = cardinal(d - 9) + "クニチ"
    else:
        day = re.sub("ナナ$", "シチ", cardinal(d)) + "ニチ"
    return _MONTH[m] + "ガツ" + day


def year(y: int) -> str:
    if not 1 <= y <= 9999:
        raise InvalidJapaneseField()
    return re.sub("ヨン$", "ヨ", cardinal(y)) + "ネン"


def calendar_date(value: str) -> str:
    s = _narrow(value)
    if not re.fullmatch(
        r"(?:[0-9]{4}([./-])[0-9]{1,2}\1[0-9]{1,2}|[0-9]{4}年[0-9]{1,2}月[0-9]{1,2}日)", s
    ):
        raise InvalidJapaneseField()
    try:
        parsed = date(*map(int, re.findall("[0-9]+", s)))
    except ValueError:
        raise InvalidJapaneseField() from None
    return year(parsed.year) + month_day(parsed.month, parsed.day)


def expiry(value: str) -> str:
    s = _narrow(value)
    if not re.fullmatch(r"(?:0[1-9]|1[0-2])/(?:[0-9]{2}|[0-9]{4})", s):
        raise InvalidJapaneseField()
    m, y = s.split("/")
    return year(int(y) + (2000 if len(y) == 2 else 0)) + _MONTH[int(m)] + "ガツ"


def field(kind: str, value: str) -> str:
    if kind in {"account", "card", "digits", "otp", "pin", "branch", "phone", "reference"}:
        return digits(value, letters=kind == "reference", phone=kind == "phone")
    if kind in {"jpy", "amount", "usd"}:
        return quantity(value, "ドル" if kind == "usd" else "エン")
    if kind in {"rate", "annual_rate"}:
        return ("ネン" if kind == "annual_rate" else "") + quantity(value, "パーセント")
    if kind == "decimal":
        return quantity(value)
    if kind == "date":
        return calendar_date(value)
    if kind == "expiry":
        return expiry(value)
    raise InvalidJapaneseField()
