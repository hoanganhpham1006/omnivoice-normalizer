"""Bahasa Indonesia for TTS. Resolve bank fields before invoking Revo Norm.

A label or {{type:value}} determines how a number is spoken. In particular,
an identifier never passes through a cardinal-number or currency parser.
"""
from __future__ import annotations

import re
import unicodedata
from datetime import date


class InvalidField(ValueError):
    """Safe, value-free errors for client-supplied banking fields."""


_DIGITS = ["nol", "satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "delapan", "sembilan"]
_LETTERS = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                    ["a", "be", "ce", "de", "e", "ef", "ge", "ha", "i", "je", "ka", "el", "em", "en", "o", "pe", "ki", "er", "es", "te", "u", "ve", "we", "eks", "ye", "zet"]))
_MONTHS = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus", "September", "Oktober", "November", "Desember"]
_SCALES = ((10**15, "kuadriliun"), (10**12, "triliun"), (10**9, "miliar"),
           (10**6, "juta"), (1000, "ribu"), (100, "ratus"), (10, "puluh"))
_TERMS = {
    "OTP": "otepe", "PIN": "pin", "ATM": "a te em", "VA": "ve a",
    "CVV": "ce ve ve", "CVC": "ce ve ce", "SMS": "es em es", "HP": "ha pe",
    "BCA": "be ce a", "BRI": "be er i", "BNI": "be en i", "BTN": "be te en",
    "KTP": "ka te pe", "NIK": "nik", "QRIS": "kris", "OJK": "o je ka",
    "BI-FAST": "bi fast", "WIB": "waktu Indonesia barat",
    "WITA": "waktu Indonesia tengah", "WIT": "waktu Indonesia timur",
}
_TERM = re.compile(r"\b(?:" + "|".join(map(re.escape, _TERMS)) + r")\b", re.IGNORECASE)
# Accept Indonesian thousands separators and a comma fraction for rupiah.
_MONEY = r"[+-]?(?:[0-9]{1,3}(?:\.[0-9]{3})+|[0-9]+)(?:,[0-9]{1,2})?"
_DATE = r"(?:[0-9]{4}-[0-9]{2}-[0-9]{2}|[0-9]{1,2}[-/][0-9]{1,2}[-/][0-9]{4})"
_TIME = r"[0-9]{1,2}[:.][0-9]{2}"
_RATE = r"[+-]?[0-9]+(?:[,.][0-9]+)?"
_NUMBER = r"\+?[0-9](?:[ .()-]?[0-9]){1,31}"
_LINK = (
    r"(?:\s+(?:Anda|Bapak|Ibu|terakhir|adalah|yaitu|yang|berakhiran|berakhir|dengan|"
    r"nomor|tujuan|penerima|pengirim|sebesar|ini)){0,6}\s*[:=]?\s*"
)
_LABEL = (
    r"(?:nomor\s+|no\.?\s*)?(?:rekening|rek\.?|nomor nasabah|kartu(?:\s+(?:kredit|debit|ATM))?|"
    r"virtual account|VA|telepon|ponsel|telp\.?|HP|handphone|WhatsApp|"
    r"kode (?:OTP|verifikasi|akses|bank(?:\s+(?:BCA|BRI|BNI|BTN|Mandiri|CIMB|BSI))?|keamanan|transaksi|pembayaran)|"
    r"OTP|PIN|CVV|CVC|NIK|KTP|CIF)"
)
_REF = r"(?:(?:no\.?|nomor|kode)\s+)?(?:referensi(?:\s+transaksi)?|ref\.?|ID transaksi|kode transaksi|nomor transaksi)"
# A rupiah marker takes precedence over a nearby noun like "rekening".
# Also accept clearly grouped international amounts, e.g. IDR 1,250.75.
_INTL = r"[+-]?[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]{1,2})?"
_CURRENCY = re.compile(
    rf"\b(?:Rp\.?|IDR)\s*(?P<prefix>{_INTL}|{_MONEY})(?:,-)?(?:\s+rupiah\b)?"
    rf"(?!\w|[.,][0-9]|\s*(?:jt|rb|juta|ribu|miliar|triliun)\b)"
    rf"|(?<![\w.,])(?P<suffix>{_INTL}|{_MONEY})\s+rupiah\b",
    re.IGNORECASE,
)
_CLOCK_RANGE = re.compile(
    rf"\b(?P<cue>(?:pukul|jam)\s+)?(?P<start>{_TIME})\s*[-–]\s*(?P<end>{_TIME})\b",
    re.IGNORECASE,
)
_AUTO = re.compile(
    rf"(?P<ref_label>\b{_REF}\b{_LINK})(?P<ref>(?=[A-Z0-9-]{{0,39}}[0-9])[A-Z0-9-]{{2,40}})\b"
    rf"|(?P<label>\b{_LABEL}{_LINK})(?P<digits>{_NUMBER})(?!\w|[. -]?[0-9])"
    r"|(?P<phone>(?<!\w)(?:\+62|08|\(0[0-9]{2,3}\))(?:[ -]?[0-9]){7,13})(?!\w|[ -]?[0-9])"
    rf"|(?P<date>\b{_DATE}\b)"
    rf"|(?P<clock>\b(?:pukul|jam)\s+)(?P<time>{_TIME})\b"
    r"|(?P<colon>\b[0-9]{1,2}:[0-9]{2}\b)"
    rf"|(?<!\w)(?P<rate>{_RATE})\s*(?:%|persen\b)"
    r"|(?P<value_label>\b(?:sebesar|saldo(?: rekening)?|nominal|biaya(?: administrasi)?|"
    r"tagihan|cicilan|angsuran|total(?: pembayaran)?)(?:\s+(?:Anda|adalah|sebesar)){0,3}\s*:?\s+)"
    rf"(?P<value>{_MONEY})(?!\w|\s*%|[.,][0-9])",
    re.IGNORECASE,
)
_TYPED = re.compile(r"\{\{\s*([a-zA-Z_]+)\s*:\s*([^{}]{1,100})\}\}")


def _cardinal(n: int) -> str:
    if n < 10:
        return _DIGITS[n]
    if n < 12:
        return "sepuluh" if n == 10 else "sebelas"
    if n < 20:
        return _DIGITS[n - 10] + " belas"
    for factor, scale in _SCALES:
        if n >= factor:
            head, tail = divmod(n, factor)
            prefix = "se" + scale if head == 1 and factor in (100, 1000) else _cardinal(head) + " " + scale
            return prefix if not tail else prefix + " " + _cardinal(tail)
    raise AssertionError("unreachable")


def _identifier(value: str, *, letters=False, plus=False) -> str:
    value = re.sub(r"[\s.()\-]", "", value).upper()
    prefix = ""
    if plus and value.startswith("+"):
        prefix, value = "plus ", value[1:]
    if not re.fullmatch(r"[0-9A-Z]{1,40}" if letters else r"[0-9]{1,32}", value):
        raise InvalidField("Invalid identifier")
    words = [_DIGITS[int(c)] if c.isdigit() else _LETTERS[c] for c in value]
    # Small breath groups reduce omissions, especially in 16-digit card numbers.
    width = 3 if len(words) == 6 else 4
    return prefix + ", ".join(" ".join(words[i:i + width]) for i in range(0, len(words), width))


def _field(kind: str, raw: str) -> str:
    value = raw.strip()
    if kind in ("account", "card", "va", "otp", "pin", "digits", "phone", "reference"):
        return _identifier(value, letters=kind == "reference", plus=kind == "phone")
    if kind == "date" and re.fullmatch(_DATE, value):
        try:
            if len(value) == 10 and value[4] == "-":
                day = date.fromisoformat(value)
            else:
                d, m, y = map(int, re.split("[-/]", value))
                day = date(y, m, d)
        except ValueError:
            raise InvalidField("Invalid calendar date") from None
        return f"{_cardinal(day.day)} {_MONTHS[day.month-1]} {_cardinal(day.year)}"
    if kind == "time" and re.fullmatch(_TIME, value):
        hour, minute = map(int, re.split("[:.]", value))
        if hour < 24 and minute < 60:
            return _cardinal(hour) + (f" lewat {_cardinal(minute)} menit" if minute else " tepat")
    if kind == "amount":
        value = re.sub(r"^(?:Rp\.?|IDR)\s*", "", value, flags=re.IGNORECASE)
    if kind == "rate":
        value = re.sub(r"\s*(?:%|persen)$", "", value, flags=re.IGNORECASE)
    if kind in ("amount", "rate") and re.fullmatch(_MONEY if kind == "amount" else _RATE, value):
        sign = "minus " if value.startswith("-") else "plus " if value.startswith("+") else ""
        value = value.lstrip("+-")
        value = value.replace(".", "" if kind == "amount" else ",")
        whole, _, frac = value.partition(",")
        if len(whole) > 18 or len(frac) > 12:
            raise InvalidField("Number outside supported range")
        result = sign + _cardinal(int(whole))
        if kind == "rate":
            if frac:
                result += " koma " + " ".join(_DIGITS[int(c)] for c in frac)
            return result + " persen"
        cents = int(frac.ljust(2, "0"))
        return result + " rupiah" + (f" {_cardinal(cents)} sen" if cents else "")
    raise InvalidField("Invalid Indonesian field type or value")


def _money(match: re.Match) -> str:
    raw = match["prefix"] or match["suffix"]
    if re.fullmatch(_INTL, raw):
        raw = raw.replace(",", "").replace(".", ",")
    return _field("amount", raw)


def _range(match: re.Match) -> str:
    if not match["cue"] and ":" not in match[0]:
        return match[0]  # e.g. a version, score or decimal range
    return ((match["cue"] or "pukul ") + _field("time", match["start"])
            + " sampai pukul " + _field("time", match["end"]))


def _automatic(match: re.Match) -> str:
    m = match.groupdict()
    if m["ref"]:
        return m["ref_label"].rstrip() + " " + _field("reference", m["ref"])
    if m["digits"]:
        return m["label"].rstrip() + " " + _field("phone", m["digits"])
    if m["time"]:
        return m["clock"] + _field("time", m["time"])
    if m["colon"]:
        return "pukul " + _field("time", m["colon"])
    if m["value"]:
        # A balance can contain the word "rekening". It is still an
        # amount. Do not read its thousands separators as account digits.
        value = m["value"]
        sign = "minus " if value.startswith("-") else "plus " if value.startswith("+") else ""
        whole, _, fraction = value.lstrip("+-").replace(".", "").partition(",")
        if len(whole) > 18:
            raise InvalidField("Number outside supported range")
        spoken = sign + _cardinal(int(whole))
        if fraction:
            spoken += " koma " + " ".join(_DIGITS[int(c)] for c in fraction)
        return m["value_label"] + spoken
    return _field(match.lastgroup, match.group(match.lastgroup))


def normalize_id(text: str) -> str:
    from revonorm import normalize_text

    # Resolve explicitly typed spans first. Only pass ordinary words and
    # unclassified numbers through the general Indonesian engine.
    text = unicodedata.normalize("NFKC", text)
    text = _TYPED.sub(lambda m: _field(m[1].lower(), m[2]), text)
    if "{{" in text or "}}" in text:
        raise InvalidField("Malformed {{type:value}} field")
    text = _CURRENCY.sub(_money, text)
    text = _CLOCK_RANGE.sub(_range, text)
    text = _AUTO.sub(_automatic, text)
    # Separate repeated vowels at a word boundary in spelled-out names.
    # A short pause prevents "be ce a adalah" from collapsing to "be ce e".
    text = re.sub(r"\b(BCA|VA)(?=\s+a)", r"\1,", text, flags=re.IGNORECASE)
    text = _TERM.sub(lambda m: _TERMS[m[0].upper()], text)
    result = normalize_text(text, language="id")
    if not result or result.startswith("__ERROR__"):
        raise RuntimeError("Revo Norm failed")
    return result
