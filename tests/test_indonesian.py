"""Synthetic banking and general Indonesian readings, independent of the TTS server."""
import unittest
from unittest.mock import patch

import text_normalization as tn
from indonesian_normalization import InvalidField, normalize_id


class ReadingTests(unittest.TestCase):
    def test_general_revo_and_basic_prose(self):
        self.assertEqual(normalize_id("Ada 12 transaksi."), "Ada dua belas transaksi.")
        self.assertEqual(normalize_id("Selamat pagi."), "Selamat pagi.")
        self.assertEqual(normalize_id("Harga Rp1.500.000 untuk 5 unit"),
                         "Harga satu juta lima ratus ribu rupiah untuk lima unit")

    def test_identifiers(self):
        for raw, spoken in [
            ("Nomor rekening 0012-3456-78.", "Nomor rekening nol nol satu dua, tiga empat lima enam, tujuh delapan."),
            ("Nomor kartu Anda 1234 5678 9012 3456.", "Nomor kartu Anda satu dua tiga empat, lima enam tujuh delapan, sembilan nol satu dua, tiga empat lima enam."),
            ("Kode OTP Anda adalah 001234.", "Kode otepe Anda adalah nol nol satu, dua tiga empat."),
            ("PIN 0042.", "pin nol nol empat dua."),
            ("CVV 031.", "ce ve ve nol tiga satu."),
            ("Nomor referensi AB1205", "Nomor referensi a be satu, dua nol lima"),
            ("Kode bank BCA adalah 014.", "Kode bank be ce a, adalah nol satu empat."),
            ("Kode otp 021345.", "Kode otepe nol dua satu, tiga empat lima."),
            ("Nomor referensi transaksi Anda adalah AB1205.", "Nomor referensi transaksi Anda adalah a be satu, dua nol lima."),
            ("Kode bank 014", "Kode bank nol satu empat"),
            ("Nomor telepon 0812-3456-7890.", "Nomor telepon nol delapan satu dua, tiga empat lima enam, tujuh delapan sembilan nol."),
            ("VA 00001234", "ve a nol nol nol nol, satu dua tiga empat"),
            ("Hubungi +62 812-3456-7890.", "Hubungi plus enam dua delapan satu, dua tiga empat lima, enam tujuh delapan sembilan, nol."),
        ]:
            with self.subTest(raw=raw):
                self.assertEqual(normalize_id(raw), spoken)

    def test_label_context_resolves_ambiguous_digits(self):
        for raw, spoken in [
            ("Saldo rekening Anda adalah 1.250.000.", "Saldo rekening Anda adalah satu juta dua ratus lima puluh ribu."),
            ("Saldo rekening 10.000,05.", "Saldo rekening sepuluh ribu koma nol lima."),
            ("Nomor rekening tujuan adalah 000123456.", "Nomor rekening tujuan adalah nol nol nol satu, dua tiga empat lima, enam."),
            ("Nomor kartu Anda yang berakhir dengan 0012.", "Nomor kartu Anda yang berakhir dengan nol nol satu dua."),
            ("Nomor kartu yang berakhiran 0012.", "Nomor kartu yang berakhiran nol nol satu dua."),
            ("Nomor transaksi: TRX-0012.", "Nomor transaksi: te er eks nol, nol satu dua."),
            ("Nomor nasabah 000123.", "Nomor nasabah nol nol nol, satu dua tiga."),
            ("Hubungi (021) 1234-5678.", "Hubungi nol dua satu satu, dua tiga empat lima, enam tujuh delapan."),
            ("Bunga sebesar 3,50%.", "Bunga sebesar tiga koma lima nol persen."),
        ]:
            with self.subTest(raw=raw):
                self.assertEqual(normalize_id(raw), spoken)

    def test_amounts_rates_and_temporal(self):
        for raw, spoken in [
            ("Saldo rekening Anda 1.250.000 rupiah.", "Saldo rekening Anda satu juta dua ratus lima puluh ribu rupiah."),
            ("Saldo rekening Anda sebesar 1250000 rupiah.", "Saldo rekening Anda sebesar satu juta dua ratus lima puluh ribu rupiah."),
            ("Biaya administrasi sebesar 15000.", "Biaya administrasi sebesar lima belas ribu."),
            ("IDR 1,250.75", "seribu dua ratus lima puluh rupiah tujuh puluh lima sen"),
            ("Rp 100.000,-", "seratus ribu rupiah"),
            ("Setor Rp50rb atau Rp 2,5 juta.", "Setor lima puluh ribu rupiah atau dua juta lima ratus ribu rupiah."),
            ("Pukul 09:00-17:00 WIB.", "Pukul sembilan tepat sampai pukul tujuh belas tepat waktu Indonesia barat."),
            ("Rp1.000,00", "seribu rupiah"),
            ("IDR 1.250.000,50", "satu juta dua ratus lima puluh ribu rupiah lima puluh sen"),
            ("Rp 2.005,05", "dua ribu lima rupiah lima sen"),
            ("Rp0", "nol rupiah"),
            ("Rp10.000.000.000", "sepuluh miliar rupiah"),
            ("Rp101.000", "seratus satu ribu rupiah"),
            ("12.000 rupiah", "dua belas ribu rupiah"),
            ("Bunga 3,50%", "Bunga tiga koma lima nol persen"),
            ("Bunga 5,25 persen.", "Bunga lima koma dua lima persen."),
            ("Bunga 0.05%.", "Bunga nol koma nol lima persen."),
            ("Tanggal 2026-12-13", "Tanggal tiga belas Desember dua ribu dua puluh enam"),
            ("13/12/2026 pukul 09:05 WIB", "tiga belas Desember dua ribu dua puluh enam pukul sembilan lewat lima menit waktu Indonesia barat"),
            ("Jam 08.00", "Jam delapan tepat"),
        ]:
            with self.subTest(raw=raw):
                self.assertEqual(normalize_id(raw), spoken)

    def test_explicit_fields_override_heuristics(self):
        self.assertEqual(normalize_id("{{account:0012}} dan {{amount:0012}}."),
                         "nol nol satu dua dan dua belas rupiah.")
        for kind in ("otp", "pin", "account", "card", "phone", "va", "digits"):
            with self.subTest(kind=kind):
                self.assertEqual(normalize_id("{{" + kind + ":0001}}"), "nol nol nol satu")
        self.assertEqual(normalize_id("{{reference:AB-012}}"), "a be nol satu, dua")
        self.assertEqual(normalize_id("{{rate:3,70}}"), "tiga koma tujuh nol persen")
        self.assertEqual(normalize_id("{{date:29/02/2024}}"), "dua puluh sembilan Februari dua ribu dua puluh empat")
        self.assertEqual(normalize_id("pukul {{time:08:12}}"), "pukul delapan lewat dua belas menit")

    def test_invalid_fields_fail_closed(self):
        for raw in ("{{unknown:11}}", "{{account:AB}}", "{{amount:1.25}}", "{{otp:}}",
                    "{{rate:abc}}", "{{date:31/02/2026}}", "{{time:25:08}}",
                    "{{phone:-}}", "{{rate:4.2", "{{amount:1234567890123456789}}"):
            with self.subTest(raw=raw), self.assertRaises(InvalidField):
                normalize_id(raw)

    def test_flag_and_sensitive_data(self):
        tn.warmup(["id"])
        before = tn._normalize_cached.cache_info()
        text = "Rekening 001122."
        self.assertTrue(tn.normalize("id", text)[2])
        self.assertEqual(before, tn._normalize_cached.cache_info())
        with patch.dict(tn.LANG_ENABLED, id=False):
            self.assertEqual(tn.normalize("id", text), (text, 0.0, False))
