"""Regression tests for the normalization layer (text_normalization.py).

Run inside an env with WeTextProcessing, pyopenjtalk-plus, soe-vinorm and revonorm
installed (see the top-level README):

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import text_normalization  # noqa: E402


class NormalizerBehaviourTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        loaded = text_normalization.warmup()
        if not all(loaded.values()):
            raise unittest.SkipTest(f"normalizers unavailable: {loaded}")

    def test_vietnamese_expands_non_standard_words(self) -> None:
        out, _, applied = text_normalization.normalize(
            "vn", "Cuộc họp ngày 25/12/2023."
        )
        self.assertTrue(applied)
        self.assertIn("hai mươi lăm tháng mười hai", out)
        self.assertNotIn("25", out)

    def test_japanese_expands_non_standard_words(self) -> None:
        out, _, applied = text_normalization.normalize(
            "jp", "2023/11/14に150,000円を支払いました。"
        )
        self.assertTrue(applied)
        self.assertNotIn("150,000", out)
        self.assertNotIn("2023/11/14", out)
        # The rewritten fragments come back as a kana reading.
        self.assertIn("ジューゴマン", out)
        self.assertIn("ニセンニジューサンネン", out)

    def test_japanese_large_numbers_use_the_man_unit_throughout(self) -> None:
        """25万 is 250,000 in units of 万 (10,000), read "nijuugo-man" - not
        digit-by-digit and not left with a stray kanji "万" dangling off the
        kana digits just because the source text already spelled it out."""
        for text in ("25万円です。", "250000円です。"):
            with self.subTest(text=text):
                out, _, applied = text_normalization.normalize("jp", text)
                self.assertTrue(applied)
                self.assertIn("ニジューゴマン", out)
                self.assertNotIn("万", out)

    def test_japanese_large_numbers_reach_the_oku_unit(self) -> None:
        """tn.japanese's own Cardinal grammar only groups correctly up to 8
        digits; at 1億 (100,000,000) and above it fails unpredictably
        (digit-by-digit, or a literal comma/zero-run leaking into the
        output), so this codebase converts numbers at or above that
        boundary itself. Covers the user-reported example (1,500,000,000)."""
        for text, reading in (
            ("100,000,000円です。", "イチオク"),
            ("1,500,000,000円です。", "ジューゴオク"),
        ):
            with self.subTest(text=text):
                out, _, applied = text_normalization.normalize("jp", text)
                self.assertTrue(applied)
                self.assertIn(reading, out)
                self.assertNotIn(",", out)

    def test_japanese_large_numbers_reach_the_cho_unit(self) -> None:
        """1兆 (10**12) must also group correctly, including the
        euphonic contraction on 一兆 (イッチョー,
        not イチチョー)."""
        out, _, applied = text_normalization.normalize(
            "jp", "予算は1,000,000,000,000円を予定しています。"
        )
        self.assertTrue(applied)
        self.assertIn("イッチョー", out)
        self.assertNotIn(",", out)

    def test_japanese_numbers_below_the_oku_boundary_are_unaffected(self) -> None:
        """8-digit numbers are already grouped correctly by tn.japanese
        today; the new large-number path must not touch them."""
        for text in ("99,999,999円です。", "99999999円です。"):
            with self.subTest(text=text):
                out, _, applied = text_normalization.normalize("jp", text)
                self.assertTrue(applied)
                self.assertNotIn(",", out)

    def test_japanese_bare_long_digit_runs_stay_literal(self) -> None:
        """A bare (no-comma) 9+-digit run is conventionally an identifier,
        not a quantity - it must stay exactly as written, not be read as a
        giant cardinal number and not fall back to a spelled-out reading."""
        text = "整理番号は123456789012です。"
        out, _, applied = text_normalization.normalize("jp", text)
        self.assertIn("123456789012", out)
        self.assertFalse(applied)

    def test_japanese_hyphen_less_phone_numbers_are_left_as_written(self) -> None:
        """Extends the phone-number protection below to unhyphenated
        numbers, which previously fell through to the same broken
        large-number path as any other bare digit run."""
        out, _, _ = text_normalization.normalize(
            "jp", "電話は09012345678までお願いします。"
        )
        self.assertIn("09012345678", out)

    def test_japanese_bracketed_large_number_is_not_mistaken_for_a_quantity(self) -> None:
        """A comma-grouped number inside a [tag] must survive byte-identical,
        same as any other tag content - the large-number rewrite must not
        reach inside a protected span."""
        text = "彼は [pron 1,500,000,000] と言った。"
        out, _, _ = text_normalization.normalize("jp", text)
        self.assertIn("[pron 1,500,000,000]", out)

    def test_japanese_large_number_with_decimal_tail_is_left_alone(self) -> None:
        """A decimal remainder on a >=1-oku amount is a deliberate non-goal
        for _ja_expand_large_numbers: it must leave the whole match (integer
        + decimal) untouched rather than convert only the integer part and
        strand the decimal next to a kanji character - that adjacency is
        what confuses sentence-terminator restoration into inserting a
        spurious extra full stop. (tn.japanese's own, separate, pre-existing
        handling of the untouched comma+decimal text is unaffected either
        way - the guarantee here is no *new* corruption from this fix.)"""
        self.assertEqual(
            text_normalization._ja_expand_large_numbers("1,500,000,000.5ドルです。"),
            "1,500,000,000.5ドルです。",
        )
        out, _, _ = text_normalization.normalize("jp", "残高は1,500,000,000.5ドルです。")
        self.assertEqual(out.count("。"), 1)

    def test_japanese_numbers_at_or_above_kyo_are_left_alone(self) -> None:
        """pyopenjtalk cannot reliably read a 10**16-scale (京) reading as a
        number (empirically it mis-segments it as a proper name), so
        _ja_expand_large_numbers deliberately stops short of that magnitude
        even though the underlying algorithm supports it. Checked directly
        against the converter rather than through the full pipeline, because
        tn.japanese's own (separate, out-of-scope) handling of an untouched
        10**16-scale comma number is not itself byte-identical passthrough,
        which would otherwise make this assertion about the wrong thing."""
        text = "10,000,000,000,000,000円"
        self.assertEqual(text_normalization._ja_expand_large_numbers(text), text)
        # One order of magnitude below the ceiling still converts normally.
        self.assertNotEqual(
            text_normalization._ja_expand_large_numbers("1,000,000,000,000,000円"),
            "1,000,000,000,000,000円",
        )

    def test_japanese_month_counter_uses_gatsu_not_getsu(self) -> None:
        """N月 (a calendar month) is always read "-gatsu", with irregular
        readings for 4/7/9 - never the generic "-getsu" reading, which only
        applies to the ヶ月/か月 duration counter."""
        for text, reading in (
            ("1月に行きます。", "イチガツ"),
            ("4月に行きます。", "シガツ"),
            ("7月に行きます。", "シチガツ"),
            ("9月に行きます。", "クガツ"),
            ("12月に行きます。", "ジューニガツ"),
        ):
            with self.subTest(text=text):
                out, _, applied = text_normalization.normalize("jp", text)
                self.assertTrue(applied)
                self.assertIn(reading, out)
                self.assertNotIn("ゲツ", out)
                self.assertNotIn("月", out)

    def test_japanese_phone_numbers_are_left_as_written(self) -> None:
        """The model reads a written phone number better than any spelled-out
        form, so that span is protected from the grammar."""
        out, _, _ = text_normalization.normalize("jp", "電話は090-1234-5678です。")
        self.assertIn("090-1234-5678", out)

    def test_japanese_letter_after_digit_is_read_by_name(self) -> None:
        """A capital letter right after a digit run is part of the same token
        (4R, 4K) and must get its letter-name reading together with the
        digits - the model was heard saying "Four アール" for a bare "4R". The
        reading is the dictionary's own; pyopenjtalk's kana formatter merely
        drops it."""
        for text, reading in (
            ("4R", "ヨンアール"),
            ("部屋は4Rです。", "ヨンアール"),
            ("12R", "ジューニアール"),
            ("4K", "ヨンケイ"),
        ):
            with self.subTest(text=text):
                out, _, applied = text_normalization.normalize("jp", text)
                self.assertTrue(applied)
                self.assertIn(reading, out)
                self.assertFalse(any("A" <= c <= "Z" for c in out), out)

    def test_japanese_letter_before_digit_is_read_by_name(self) -> None:
        """The same for a letter run *before* the digits (A4, B5, H2O): the
        letters are pulled into the digits' kana span out of the preceding
        untouched text."""
        for text, reading in (
            ("A4サイズ", "エイヨンサイズ"),
            ("B5判", "ビーゴ判"),
            ("H2O", "エイチニオー"),
        ):
            with self.subTest(text=text):
                out, _, applied = text_normalization.normalize("jp", text)
                self.assertTrue(applied)
                self.assertIn(reading, out)

    def test_japanese_units_and_latin_words_are_not_read_as_letters(self) -> None:
        """Unit symbols are verbalized by the grammar before the kana step
        (4V is volts, not ブイ), and a Latin word next to a number is left for
        the model - only a run of at most four capitals is ever folded."""
        for text, expected in (
            ("4V", "ヨンボルト"),
            ("10KB", "ジュッキロバイト"),
            ("100km", "ヒャッキロメートル"),
            ("USBメモリ", "USBメモリ"),
            ("Windows11", "Windows"),
            ("iPhone 15", "iPhone "),
        ):
            with self.subTest(text=text):
                out, _, _ = text_normalization.normalize("jp", text)
                self.assertIn(expected, out)

    def test_japanese_acronym_next_to_punctuation_stays_raw(self) -> None:
        """tn.japanese folds （） to ASCII, so a parenthesis is itself a
        rewritten chunk in the diff. The letter fold must key off a rewritten
        *digit* run; otherwise every parenthesised acronym gets read as letter
        names (measured: 102 vs 41 changed real sentences)."""
        out, _, _ = text_normalization.normalize("jp", "欧州連合（EU）は45%です。")
        self.assertIn("（EU）", out)
        self.assertIn("ヨンジューゴパーセント", out)

    def test_japanese_kana_reading_keeps_dictionary_letter_names(self) -> None:
        """_to_kana must match pyopenjtalk.g2p(kana=True) except that alphabet
        symbols keep their pronunciation: other symbols still come back as
        written, and the devoiced-mora mark is stripped as g2p does."""
        self.assertEqual(text_normalization._to_kana("四R"), "ヨンアール")
        self.assertEqual(text_normalization._to_kana("X"), "エックス")
        self.assertEqual(text_normalization._to_kana("("), "（")

    def test_plain_sentences_are_left_alone(self) -> None:
        """A sentence with nothing to normalize must come back byte-identical,
        so enabling the layer cannot change prosody on ordinary traffic."""
        for lang, text in (
            ("vn", "Xin chào, hôm nay trời đẹp."),
            ("jp", "こんにちは、世界。"),
        ):
            with self.subTest(lang=lang):
                out, _, applied = text_normalization.normalize(lang, text)
                self.assertEqual(out, text)
                self.assertFalse(applied)

    def test_bracketed_spans_survive(self) -> None:
        """Non-verbal tags and CMU pronunciation hints are parsed by the model
        out of the text; a normalizer must not rewrite them."""
        for lang, text, tag in (
            ("vn", "Anh ấy cười [laughter] rồi nói 5 câu.", "[laughter]"),
            ("jp", "彼は [sigh] と言って3回うなずいた。", "[sigh]"),
            ("vn", "Từ [B EY1 S] có 2 âm tiết.", "[B EY1 S]"),
        ):
            with self.subTest(text=text):
                out, _, _ = text_normalization.normalize(lang, text)
                self.assertIn(tag, out)

    def test_failure_falls_back_to_the_original_text(self) -> None:
        """Ordinary Vietnamese text passes through on backend failure."""
        class _Exploding:
            def __call__(self, text: str) -> str:
                raise RuntimeError("boom")

        original = text_normalization._BACKENDS["vn"]
        text_normalization._BACKENDS["vn"] = _Exploding()
        text_normalization._normalize_cached.cache_clear()
        self.addCleanup(text_normalization._normalize_cached.cache_clear)
        self.addCleanup(
            text_normalization._BACKENDS.__setitem__, "vn", original)

        text = "Giá 150.000 đồng."
        out, _, applied = text_normalization.normalize("vn", text)
        self.assertEqual(out, text)
        self.assertFalse(applied)

    def test_oversized_input_passes_through(self) -> None:
        text = "một " * (text_normalization.MAX_CHARS)
        out, _, applied = text_normalization.normalize("vn", text)
        self.assertEqual(out, text)
        self.assertFalse(applied)

    def test_vietnamese_dot_decimals_read_as_decimals(self) -> None:
        """soe-vinorm treats "." as a thousands/date separator, so a dot-decimal
        such as "6.6" came out as a date ("sáu tháng sáu"). It must read as a
        decimal ("sáu phẩy sáu"), the same as the comma form."""
        for text, reading in (
            ("6.6", "sáu phẩy sáu"),
            ("Điểm trung bình là 6.6.", "Điểm trung bình là sáu phẩy sáu."),
            ("Giá 1.5 triệu", "Giá một phẩy năm triệu"),
            ("0.5", "không phẩy năm"),
            ("10.25", "mười phẩy hai mươi lăm"),
            ("tăng 12.75% so với", "tăng mười hai phẩy bảy mươi lăm phần trăm so với"),
        ):
            with self.subTest(text=text):
                out, _, _ = text_normalization.normalize("vn", text)
                self.assertEqual(out, reading)

    def test_vietnamese_two_digit_fractions_read_as_a_number(self) -> None:
        """soe-vinorm reads fractions digit by digit ("bốn phẩy bảy năm"). A
        two-digit fraction is read as a number, as a Vietnamese speaker says
        it; a leading zero keeps the digit reading so the zero is not lost."""
        for text, reading in (
            ("4.75%", "bốn phẩy bảy mươi lăm phần trăm"),
            ("4,75%", "bốn phẩy bảy mươi lăm phần trăm"),
            ("lãi suất là 4.75% trên năm",
             "lãi suất là bốn phẩy bảy mươi lăm phần trăm trên năm"),
            ("1.234,56 đồng",
             "một nghìn hai trăm ba mươi tư phẩy năm mươi sáu đồng"),
            ("4.05%", "bốn phẩy không năm phần trăm"),
            ("6.8%", "sáu phẩy tám phần trăm"),
            ("kỳ hạn 12, 24 tháng", "kỳ hạn mười hai, hai mươi tư tháng"),
        ):
            with self.subTest(text=text):
                out, _, _ = text_normalization.normalize("vn", text)
                self.assertEqual(out, reading)

    def test_vietnamese_decimal_word(self) -> None:
        """Decimals are spoken with an explicit word, "phẩy" by default and
        configurable; fractions other than 10-99 are read digit by digit, and a
        literal "phẩy" in the input is left alone."""
        f = text_normalization._vi_spell_decimals
        self.assertEqual(f("3,1%"), "3 phẩy 1%")
        self.assertEqual(f("3,1%", "chấm"), "3 chấm 1%")
        self.assertEqual(f("12,125%"), "12 phẩy 1 2 5%")
        self.assertEqual(f("4,05%"), "4 phẩy 0 5%")
        self.assertEqual(f("lúc 14,30"), "lúc 14,30")
        for text, reading in (
            ("từ 3.1% đến 3.3% một năm",
             "từ ba phẩy một phần trăm đến ba phẩy ba phần trăm một năm"),
            ("12,125%", "mười hai phẩy một hai năm phần trăm"),
            ("dấu phẩy", "dấu phẩy"),
        ):
            with self.subTest(text=text):
                out, _, _ = text_normalization.normalize("vn", text)
                self.assertEqual(out, reading)

    def test_vietnamese_all_caps_names_are_title_cased(self) -> None:
        """The vn tokenizer splits capitals into letter fragments, so a name
        written "NGUYỄN NGỌC QUỲNH" was read as gibberish. Capitalised names go
        to title case; acronyms (no diacritics, not a Vietnamese syllable, or
        no form of address in front) keep their capitals."""
        for text, reading in (
            ("Cho em hỏi em đang nói chuyện với anh NGUYỄN NGỌC QUỲNH đúng không ạ?",
             "Cho em hỏi em đang nói chuyện với anh Nguyễn Ngọc Quỳnh đúng không ạ?"),
            ("anh TRẦN VĂN AN", "anh Trần Văn An"),
            ("anh QUỲNH, chị HOA", "anh Quỳnh, chị Hoa"),
            ("XIN CHÀO QUÝ KHÁCH", "Xin Chào Quý Khách"),
            ("BIDV HÀ NỘI", "BIDV Hà Nội"),
            ("tài khoản BIDV", "tài khoản BIDV"),
            ("anh BIDV", "anh BIDV"),
            ("khách hàng VIP", "khách hàng VIP"),
            ("BIDV SMART BANKING", "BIDV SMART BANKING"),
            ("[laughter] anh QUỲNH", "[laughter] anh Quỳnh"),
        ):
            with self.subTest(text=text):
                out, _, _ = text_normalization.normalize("vn", text)
                self.assertEqual(out, reading)

    def test_vietnamese_dot_grouping_and_dates_are_untouched(self) -> None:
        """Only unambiguous dot-decimals are rewritten: three-digit groups stay
        thousands, and multi-dot runs and date cues stay dates."""
        f = text_normalization._vi_dot_decimals_to_comma
        for text in ("150.000 đồng", "1.500.000", "6.6.2023", "ngày 6.6",
                     "192.168.1.1", "v6.6", "1.234,5"):
            with self.subTest(text=text):
                self.assertEqual(f(text), text)
        out, _, _ = text_normalization.normalize("vn", "150.000 đồng")
        self.assertEqual(out, "một trăm năm mươi nghìn đồng")

    def test_japanese_letter_reading_test_set(self) -> None:
        """tests/data/ja_letter_readings.jsonl is the contract for the
        letter-reading rule: 37 target rows, 19 guards, 19 regressions and
        one pinned known limitation, each with the exact full output and the
        `applied` flag. tests/check_ja_letter_readings.py shows every
        failure side by side."""
        data = Path(__file__).with_name("data") / "ja_letter_readings.jsonl"
        with data.open(encoding="utf-8") as fh:
            cases = [json.loads(line) for line in fh if line.strip()]
        self.assertEqual(len(cases), 76)
        for case in cases:
            with self.subTest(id=case["id"], kind=case["kind"], text=case["input"]):
                out, _, applied = text_normalization.normalize("jp", case["input"])
                worker = text_normalization.mecari_runtime.worker
                key = "legacy" if "legacy" in case and not worker.ready else "expected"
                self.assertEqual(out, case[key])
                self.assertEqual(applied, case["applied"])

    def test_health_payload_reports_all_languages(self) -> None:
        status = text_normalization.available()
        self.assertTrue(status["enabled"])
        self.assertEqual(sorted(status["languages"]), ["id", "jp", "vn"])
        for lang in ("jp", "vn", "id"):
            self.assertTrue(status["languages"][lang]["ready"])
        self.assertFalse(status["languages"]["jp"]["mecari"]["pitch"])


if __name__ == "__main__":
    unittest.main()
