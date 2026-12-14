"""Japanese readings, protected fields and the optional local pronunciation worker."""

from __future__ import annotations

import json
import os
import signal
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import japanese_banking as bank
import japanese_normalization as ja
import mecari_runtime as runtime
import text_normalization as tn


HAS_RUNTIME = runtime.ENABLED and runtime.ROOT.exists()


def echo(text):
    return text


def offline(text):
    return ja.normalize(text, echo, lambda _: None)


class FieldTests(unittest.TestCase):
    def test_digit_strings(self):
        for kind in ("otp", "pin", "account", "branch", "card", "digits"):
            with self.subTest(kind=kind):
                self.assertEqual(offline("{{" + kind + ":００１-９}}"), "ゼロゼロイチキュー")
        self.assertEqual(offline("{{phone:+81-03}}"), "プラスハチイチゼロサン")
        self.assertEqual(offline("{{reference:ab-0001}}"), "エービーゼロゼロゼロイチ")

    def test_numbers_and_units(self):
        cases = [
            ("{{amount:0}}", "ゼロエン"),
            ("{{jpy:−1,800}}", "マイナスセンハッピャクエン"),
            ("{{usd:+1.20}}", "プラスイッテンニーゼロドル"),
            ("{{rate:30}}", "サンジュッパーセント"),
            ("{{annual_rate:1.25}}", "ネンイッテンニーゴーパーセント"),
            ("{{decimal:150.25}}", "ヒャクゴジュッテンニーゴー"),
            ("{{jpy:1,000,000,000,000}}", "イッチョーエン"),
            ("{{jpy:320,603,800}}", "サンオクニセンロクジューマンサンゼンハッピャクエン"),
            ("{{date:2024-02-29}}", "ニセンニジューヨネンニガツニジュークニチ"),
            ("{{expiry:08/29}}", "ニセンニジューキューネンハチガツ"),
            ("{{expiry:08/2029}}", "ニセンニジューキューネンハチガツ"),
        ]
        for source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual(offline(source), expected)

    def test_invalid_fields_never_spoken(self):
        cases = [
            "{{pin:}}",
            "{{otp:12x4}}",
            "{{account:00,123}}",
            "{{card:0001-}}",
            "{{branch:-001}}",
            "{{digits:1.2}}",
            "{{phone:1+00}}",
            "{{reference:ß1}}",
            "{{reference:--012}}",
            "{{rate:1.2.3}}",
            "{{jpy:2,34}}",
            "{{usd:5e3}}",
            "{{amount:10000000000000000}}",
            "{{decimal:1.123456789}}",
            "{{date:2023-02-29}}",
            "{{date:2026/04-01}}",
            "{{expiry:13/25}}",
            "{{unknown:0001}}",
            "{{otp:0123}",
            "{{otp:02\n23}}",
            "｛｛otp：12x4｝｝",
            "{{otp:" + "2" * 33 + "}}",
        ]
        for s in cases:
            with (
                self.subTest(s=s),
                self.assertRaisesRegex(bank.InvalidJapaneseField, "^Invalid Japanese banking field$"),
            ):
                offline("確認します。" + s + "です。")

    def test_inferred_fields_and_negative_guards(self):
        for s, expected in [
            ("認証コードは123456です。", "認証コードはイチニサンヨンゴロクです。"),
            ("口座番号は００１２３４５。", "口座番号はゼロゼロイチニサンヨンゴ。"),
            ("下4桁は1234", "下ヨンケタはイチニサンヨン"),
            ("受付番号はAB-012", "受付番号はエービーゼロイチニ"),
            (
                "カードの有効期限は08/29です。",
                "カードの有効期限はニセンニジューキューネンハチガツです。",
            ),
            ("金利は年1.25％です。", "金利はネンイッテンニーゴーパーセントです。"),
            ("1ドル150.25円", "イチドル、ヒャクゴジュッテンニーゴーエン"),
            ("暗証番号は4桁です。", "暗証番号は4桁です。"),
            ("残高は123456円", "残高は123456円"),
            ("口座番号は090-1234-5678", "口座番号は090-1234-5678"),
            ("123456", "123456"),
        ]:
            with self.subTest(s=s):
                self.assertEqual(offline(s), expected)

    def test_products_and_regional_dictionary(self):
        self.assertEqual(offline("新NISAとiDeCo"), "新ニーサとイデコ")
        self.assertEqual(offline("大阪の日本橋と東京の日本橋"), "大阪のニッポンバシと東京のニホンバシ")
        self.assertEqual(offline("大阪市浪速区日本橋"), "大阪市浪速区ニッポンバシ")
        for text in ("日本橋支店", "CNISA2", "videoconference"):
            self.assertEqual(offline(text), text)

    def test_model_never_sees_marked_identifiers_or_tags(self):
        text = "[B EY1 S] 受付番号はAB-0203。認証コードは123456。{{account:0009}}は4月1日。"
        scan = mock.Mock(return_value=None)
        out = ja.normalize(text, echo, scan)
        scan.assert_called_once()
        ctx = scan.call_args.args[0]
        self.assertEqual(ctx.index("4月1日"), text.index("4月1日"))
        for hidden in ["B EY1", "AB-0203", "123456", "0009"]:
            self.assertNotIn(hidden, ctx)
        self.assertIn("[B EY1 S]", out)
        self.assertIn("シガツツイタチ", out)
        self.assertIn("ゼロゼロゼロキュー", out)

    def test_literal_tags_and_phone_grouping_survive(self):
        text = "[sigh] [5G] 03-0000-1234 [B EY1 S]：2026-04-01"
        self.assertEqual(offline(text), text.split("2026")[0] + "ニセンニジューロクネンシガツツイタチ")

    def test_whitespace_and_reference_boundaries(self):
        self.assertEqual(offline("受付番号 は ： 2A"), "受付番号 は : ニエー")
        for label in ("口座番号", "受付番号", "カードの有効期限"):
            text = label + (" " * 3500) + "です。"
            self.assertEqual(offline(text), text)

    def test_scope_and_alignment(self):
        scan = mock.Mock(return_value=None)
        for s in (
            "ご利用ありがとうございます。",
            "1日かかります。",
            "10分の1",
            "10分割",
            "10分野",
            "M18X",
            "4部屋",
            "9時間",
            "[10分]",
            "あ" * runtime.MAX_INPUT + "5G",
        ):
            self.assertEqual(ja.normalize(s, echo, scan), s)
        scan.assert_not_called()
        for tokens in [
            [["", "5G", "ABC"]],
            [["", "5", "ご"]],
            [["", "QG", "ごじー"]],
            [["", "5G", "[sigh]"]],
            [["", "5G", ""]],
        ]:
            self.assertEqual(ja.normalize("5G", echo, lambda _, result=tokens: result), "5G")
        self.assertEqual(
            ja.normalize("5G", echo, lambda _: [["", "5G", "ふぁいぶじー"]]), "ファイブジー"
        )

    def test_no_prediction_preserves_dates_and_minutes(self):
        self.assertEqual(offline("毎月1日の10分間。"), "毎月、ツイタチのジュップンカン。")
        self.assertEqual(
            offline("2月20日、7月17日、4月24日"),
            "ニガツハツカ、シチガツジューシチニチ、シガツニジューヨッカ",
        )
        self.assertEqual(offline("毎月1日間"), "毎月1日間")
        self.assertEqual(offline("毎月1日ずつ"), "毎月1日ずつ")
        self.assertEqual(offline("毎月1日のみ"), "毎月、ツイタチのみ")
        self.assertEqual(offline("4月1日は4月1日です。"), "シガツツイタチはシガツツイタチです。")


class NormalizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not tn.warmup(["jp"])["jp"]:
            raise RuntimeError("Japanese baseline must be installed")

    def test_protected_text_bypasses_cache(self):
        tn._normalize_cached.cache_clear()
        for text in [
            "{{otp:0001}}",
            "｛｛pin：００１２｝｝",
            "ＯＴＰは１２３４です。",
            "口座番号は1234567。",
            "年1.25％",
            "カード番号は1111 2222 3333 4444",
            "予約番号はAB-002",
        ]:
            with self.subTest(text=text):
                self.assertTrue(bank.sensitive(text))
                self.assertTrue(tn.normalize("jp", text)[0])
                self.assertEqual(tn._normalize_cached.cache_info().currsize, 0)
        tn.normalize("jp", "次回は4月1日です。")
        tn.normalize("jp", "次回は4月1日です。")
        if runtime.worker.ready or not runtime.ENABLED:
            self.assertGreater(tn._normalize_cached.cache_info().hits, 0)

    def test_language_switch(self):
        text = "口座番号は00123、あと10分。"
        with mock.patch.dict(tn.LANG_ENABLED, jp=False):
            self.assertEqual(tn.normalize("jp", text), (text, 0.0, False))

    def test_legacy_seven_pinned_readings_still_available(self):
        cases = (Path(__file__).parent / "data/ja_letter_readings.jsonl").read_text().splitlines()
        rows = [r for r in map(json.loads, cases) if "legacy" in r]
        self.assertEqual(len(rows), 7)
        with mock.patch.object(runtime, "ENABLED", False):
            for row in rows:
                with self.subTest(s=row["input"]):
                    self.assertEqual(tn._BACKENDS["jp"](row["input"]), row["legacy"])

    def test_japanese_failure_modes(self):
        with mock.patch.dict(tn._BACKENDS, jp=mock.Mock(side_effect=ValueError("secret"))):
            self.assertEqual(tn.normalize("jp", "予期しない障害です。")[0], "予期しない障害です。")
            with self.assertRaisesRegex(RuntimeError, "^Japanese normalizer unavailable$"):
                tn.normalize("jp", "{{otp:1234}}")
        with self.assertRaises(bank.InvalidJapaneseField):
            tn.normalize("jp", "あ" * tn.MAX_CHARS + "{{pin:0001}}")


class WorkerTests(unittest.TestCase):
    def test_missing_assets_fail_gracefully(self):
        with tempfile.TemporaryDirectory() as td:
            worker = runtime.Worker(Path(td))
            self.addCleanup(worker.close)
            self.assertFalse(worker.warmup())
            self.assertIsNone(worker.analyze("あと10分"))
            self.assertEqual(worker.failures, 1)

    @unittest.skipUnless(HAS_RUNTIME, "Mecari disabled or not installed")
    def test_live_pronunciation_model_and_context(self):
        self.assertTrue(tn.warmup(["jp"])["jp"])
        worker = runtime.worker
        self.assertTrue(worker.ready)
        self.assertFalse(worker.status()["pitch"])
        self.assertEqual(worker.status()["model"], "mecari_prons")
        start = worker.calls
        for source, fragment in [
            ("締め日は毎月1日です。", "毎月、ツイタチ"),
            ("開設に1日かかります。", "イチニチ"),
            ("あと10分ほどお待ちください。", "ジュップン"),
            ("２０１１－０３－０６に契約", "サンガツムイカ"),
            ("毎月１日の９時１０分に振り込みます。", "クジジュップン"),
            ("第2章をご確認ください。", "ダイニショー"),
            ("取引は136件です。", "ヒャクサンジューロッケン"),
            ("5G回線", "ファイブジー"),
        ]:
            with self.subTest(source=source):
                self.assertIn(fragment, tn._BACKENDS["jp"](source))
        self.assertGreaterEqual(worker.calls - start, 7)

    @unittest.skipUnless(HAS_RUNTIME, "Mecari disabled or not installed")
    def test_two_threads_never_mix_results(self):
        self.assertTrue(runtime.worker.warmup())
        samples = ["明日5G回線が開通します。", "本日は4月1日です。", "第19章です。", "あと10分。"] * 20
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(runtime.worker.analyze, samples))
        for source, tokens in zip(samples, results):
            self.assertTrue(tokens)
            self.assertEqual("".join(space + word for space, word, _ in tokens), source)

    @unittest.skipUnless(HAS_RUNTIME and os.name == "posix", "requires a local Mecari worker")
    def test_own_child_timeout_and_background_recovery(self):
        # This worker is created by this test. No system or service PIDs are used.
        worker = runtime.Worker()
        self.addCleanup(worker.close)
        self.assertTrue(worker.warmup())
        child = worker._p
        child.send_signal(signal.SIGSTOP)
        start = time.monotonic()
        self.assertIsNone(worker.analyze("あと10分。"))
        self.assertLess(time.monotonic() - start, 1)
        self.assertFalse(worker.ready)
        self.assertIsNotNone(child.poll())
        self.assertEqual(worker.failures, 1)
        worker._retry_at = 0
        self.assertIsNone(worker.analyze("あと10分。"))
        limit = time.monotonic() + 20
        while worker._recovering and time.monotonic() < limit:
            time.sleep(0.02)
        self.assertTrue(worker.ready)
        self.assertEqual(worker.starts, 2)
        self.assertIn("じゅっぷん", "".join(t[2] for t in worker.analyze("あと10分。")))
        worker.close()
        self.assertFalse(worker.ready)
        self.assertIsNone(worker.analyze("5G"))
