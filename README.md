# omnivoice-normalizer

Convert Japanese, Vietnamese and Indonesian text into spoken form before
speech synthesis. This is a standalone CPU library. It needs neither a GPU
nor a running TTS server.

| Language | Input | Spoken form |
| --- | --- | --- |
| Japanese (`jp`) | `{{annual_rate:1.25}}` | ネンイッテンニーゴーパーセント |
| Vietnamese (`vn`) | `150.000 đồng` | một trăm năm mươi nghìn đồng |
| Indonesian (`id`) | `{{account:0012}} dan {{amount:0012}}.` | nol nol satu dua dan dua belas rupiah. |

## Install

Use Python 3.11 in an isolated environment. The Vietnamese dependency pins
NumPy below 2. The Japanese grammar cache must be writable by the application.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OMNIVOICE_NORM_CACHE_DIR="$HOME/.cache/omnivoice-norm"
```

If your platform lacks a Pynini wheel, create an environment with
`conda create -n omnivoice-nlp -c conda-forge python=3.11 pynini=2.1.7 pip`
and run the pip step inside that environment. Warm the libraries while
network access is available so they can fetch any missing data.

### Optional Japanese pronunciation prediction

On Linux x86-64 with `curl`, install the pinned [Mecari pronunciation
model](https://github.com/google/mecari/releases/tag/models-20261212) and
its local WebAssembly runtime. Use a new, absolute directory that the worker
can read. The default installation path is `/opt/omnivoice/mecari/20261212-v1`.

```bash
# Use this directory for a non-root installation
export OMNIVOICE_MECARI_DIR="$HOME/.local/share/omnivoice/mecari/20261212-v1"
python tools/install_mecari.py
python text_normalization.py --strict-mecari
```

The installer verifies the SHA-256 of each download, including Node.js,
the wrapper files, the pronunciation model and the license. It also accepts
`--offline-dir` pointing to the five original files named in
[the installer](tools/install_mecari.py). A changed upstream file fails
verification. Reinstall into a fresh versioned directory when upgrading.
For a root-run service, use a root-owned installation accessible to
`nobody:nogroup`. The child drops privileges before starting Node.

To run with the existing Japanese dictionary and rules alone, set
`export OMNIVOICE_JA_MECARI=0` before starting Python. Disabling prediction
preserves the banking rules and date and minute safeguards.

## Python API

Run from the repository root or place it on `PYTHONPATH`.

```python
import text_normalization as tn

ready = tn.warmup()  # or tn.warmup(["jp", "id"])
if not all(ready.values()):
    raise RuntimeError(f"Check language dependencies: {ready}")

try:
    for lang, text in [
        ("jp", "毎月1日、あと10分。認証コードは{{otp:0012}}です。"),
        ("vn", "Cuộc họp ngày 25/12/2023."),
        ("id", "Saldo Anda {{amount:1.250.000,50}}."),
    ]:
        spoken, elapsed_ms, applied = tn.normalize(lang, text)
        print(spoken, round(elapsed_ms, 2), applied)
    print(tn.available()["languages"]["jp"]["mecari"])
finally:
    tn.shutdown()
```

- `warmup()` loads the selected languages, initializes the Japanese grammar
  and dictionary and starts the optional worker. Its return value describes
  base language readiness. Check `available()["languages"]["jp"]["mecari"]["ready"]`
  separately for prediction.
- `normalize(lang, text)` returns spoken text, milliseconds and a flag
  indicating whether the text changed. Blank input, unknown languages and
  disabled paths pass through unchanged.
- `available()` reports library versions, readiness, errors, cache statistics
  and worker counters. `shutdown()` closes the child at application shutdown.

### Banking fields

Use strings to retain leading zeros. When the caller knows what a number
represents, put `{{type:value}}` in the text. Unit-bearing fields add their
own units. The examples below use synthetic data.

| Field | Japanese | Indonesian |
| --- | --- | --- |
| Digits | `otp`, `pin`, `account`, `card`, `branch`, `digits` | `otp`, `pin`, `account`, `card`, `va`, `digits` |
| Phone and reference | `{{phone:+81-03}}`, `{{reference:AB-012}}` | `{{phone:+62812}}`, `{{reference:AB-012}}` |
| Currency | `{{jpy:12,300}}`, `{{amount:12300}}`, `{{usd:1.25}}` | `{{amount:1.250.000,50}}` |
| Rates and decimals | `{{rate:0.25}}`, `{{annual_rate:1.25}}`, `{{decimal:150.25}}` | `{{rate:3,50}}` |
| Dates and times | `{{date:2026-04-01}}`, `{{expiry:08/29}}` | `{{date:13/12/2026}}`, `{{time:09:05}}` |

Invalid fields raise `japanese_banking.InvalidJapaneseField` or
`indonesian_normalization.InvalidField`, both subclasses of `ValueError`.
An unavailable Indonesian backend or a failure processing protected Japanese
text can raise `RuntimeError`. Handle these errors before synthesis. Never
retry with the raw field markers. Ordinary Japanese and Vietnamese requests
fall back to the input on normalization errors. Indonesian text and recognized
sensitive Japanese text bypass the shared LRU. Avoid logging caller data.

## Language behavior

### Japanese

[The Japanese pipeline](japanese_normalization.py) protects bracketed hints,
telephone numbers and [banking fields](japanese_banking.py). It distinguishes
`毎月1日` (first day of the month) from `1日かかります` (one day) and
reads `あと10分` as `ジュップン` in context. Recognized products include
NISA and iDeCo. For ambiguous names, supply the intended kana.

One [local worker](mecari_runtime.py) uses `mecari_prons.bin.xz` for
pronunciation only. Pitch prediction stays off. The worker receives masked
context for eligible text up to 512 characters. Only aligned kana readings
for selected spans enter the result. A 150 ms budget covers queueing and
prediction. If the process fails, new requests can trigger a background
restart after 15 seconds.

The baseline combines [WeTextProcessing](https://pypi.org/project/WeTextProcessing/)
and [pyopenjtalk-plus](https://pypi.org/project/pyopenjtalk-plus/). Rewritten
numbers and counters are read together, including irregular forms such as
4月 and 3本. A separate converter handles comma-grouped large integers from
1億 to below 京. Bracketed hints and unmarked telephone numbers are preserved.
See the [original digit and letter study](docs/research/ja-letter-readings.md)
and the [current test cases](tests/data/ja_letter_readings.jsonl) for differences
between baseline and predicted readings.

### Indonesian

[The Indonesian pipeline](indonesian_normalization.py) handles explicit
fields and clear labels before calling [Revo Norm](https://revolab-sdn-bhd.github.io/revo-norm/)
with `language="id"` for ordinary text. It distinguishes quantities from
identifiers and handles rupiah, dates, time zones and percentages. When using
VoxCPM2, pass the result to the model with `normalize=False` to avoid a second
normalization pass.

### Vietnamese

[soe-vinorm](https://pypi.org/project/soe-vinorm/) expands dates, money and
other non-standard words. The wrapper handles decimal punctuation, distinguishes
thousands grouping and date cues, and title-cases likely names in all capitals.
`OMNIVOICE_VN_DECIMAL_WORD` selects the spoken decimal separator.

## Configuration

Set environment variables before importing the module. Use `0`, `false` or
`no` to turn off enabled switches.

| Variable | Default | Effect |
| --- | --- | --- |
| `OMNIVOICE_NORMALIZE` | on | Enable normalization globally |
| `OMNIVOICE_NORMALIZE_JP`, `OMNIVOICE_NORMALIZE_VN`, `OMNIVOICE_NORMALIZE_ID` | on | Enable each language independently |
| `OMNIVOICE_JA_MECARI` | on | Enable the optional pronunciation worker |
| `OMNIVOICE_MECARI_DIR` | `/opt/omnivoice/mecari/20261212-v1` | Absolute path to the pinned worker runtime |
| `OMNIVOICE_JA_TRANSLITERATE` | off | Transliterate Latin words to katakana in the baseline |
| `OMNIVOICE_VN_DECIMAL_WORD` | `phẩy` | Vietnamese decimal separator |
| `OMNIVOICE_NORM_CACHE_DIR` | `/root/.cache/omnivoice-norm` | Japanese grammar cache |
| `OMNIVOICE_NORM_CACHE_SIZE` | `2048` | Maximum LRU entries |
| `OMNIVOICE_NORM_MAX_CHARS` | `4000` | Reject oversized Indonesian and sensitive Japanese text. Pass through ordinary JP/VN text |
| `OMNIVOICE_NORM_MAX_GROWTH` | `25` | Limit output expansion relative to input length |

## Tests and benchmarks

```bash
# With the installed worker
OMNIVOICE_JA_MECARI=1 python text_normalization.py --strict-mecari
OMNIVOICE_JA_MECARI=1 python -m unittest discover -s tests -v
OMNIVOICE_JA_MECARI=1 python tests/check_ja_letter_readings.py

# With the prediction worker disabled
OMNIVOICE_JA_MECARI=0 python -m unittest discover -s tests -v
OMNIVOICE_JA_MECARI=0 python tests/check_ja_letter_readings.py
```

The suite covers all three languages, field validation, cache isolation,
concurrent calls and recovery of a test-owned worker. Three worker tests
require an installed, enabled runtime. Both modes check 76 Japanese cases,
including seven with separate legacy expectations.

The [Japanese benchmark](benchmarks/ja_normalization/README.md) includes
10,400 synthetic sentences across 26 categories and a separate real-text set.

```bash
cd benchmarks/ja_normalization
python bench.py
python conformance.py
```

Run `python build_dataset.py` only to regenerate the checked-in datasets.
The conformance script compares against raw WeTextProcessing outputs.
Kana conversion, protected identifiers and large-number handling can all
produce expected differences. Inspect those cases separately.
