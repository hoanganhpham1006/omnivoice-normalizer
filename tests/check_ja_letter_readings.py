#!/usr/bin/env python3
"""Run the Japanese letter-reading test set and print every case.

    python tests/check_ja_letter_readings.py            # all kinds
    python tests/check_ja_letter_readings.py target     # one or more kinds
    python tests/check_ja_letter_readings.py --update   # rewrite expected values
                                                        # from the current code

The unit test ``test_japanese_letter_reading_test_set`` asserts the same file;
this script exists for re-implementation work, where seeing every failure at
once (with the expected and actual strings side by side) is what you want.
Exit status is 1 if any row mismatches.

``--update`` regenerates the ``expected``/``applied`` fields from whatever the
code produces right now. Use it only after reviewing each changed row - the
file is the contract, not a snapshot - and commit the diff with the reasoning.

Needs the same environment as the tests (WeTextProcessing, pyopenjtalk-plus)
and ``OMNIVOICE_NORM_CACHE_DIR`` pointing somewhere writable.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
DATA = Path(__file__).with_name("data") / "ja_letter_readings.jsonl"
KINDS = ("target", "guard", "regression", "known_limitation")


def load() -> list[dict]:
    with DATA.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main(argv: list[str]) -> int:
    import logging

    logging.disable(logging.WARNING)
    import text_normalization

    update = "--update" in argv
    wanted = {a for a in argv if a in KINDS} or set(KINDS)

    loaded = text_normalization.warmup(["jp"])
    if not loaded.get("jp"):
        print(f"Japanese normalizer unavailable: {text_normalization.available()}",
              file=sys.stderr)
        return 2

    enabled = text_normalization.mecari_runtime.ENABLED
    if enabled and not text_normalization.mecari_runtime.worker.ready:
        print("Mecari requested but unavailable", file=sys.stderr)
        return 2
    if not enabled and update:
        print("Enable Mecari before updating expected readings", file=sys.stderr)
        return 2
    cases = load()
    failures = 0
    per_kind: dict[str, list[int]] = {k: [0, 0] for k in KINDS}
    for case in cases:
        if case["kind"] not in wanted:
            continue
        out, _, applied = text_normalization.normalize("jp", case["input"])
        key = "expected" if enabled or "legacy" not in case else "legacy"
        ok = out == case[key] and applied == case["applied"]
        per_kind[case["kind"]][ok] += 1
        if update and not ok:
            case["expected"], case["applied"] = out, applied
        mark = "PASS" if ok else ("UPDATED" if update else "FAIL")
        print(f"{mark:7} {case['id']:4} {case['kind']:17} {case['input']!r}")
        if not ok:
            failures += 1
            print(f"        expected {case[key] if not update else '(rewritten)'!r}")
            print(f"        got      {out!r}  applied={applied}")

    if update:
        with DATA.open("w", encoding="utf-8") as fh:
            for case in cases:
                fh.write(json.dumps(case, ensure_ascii=False) + "\n")
        print(f"\nrewrote {DATA} ({failures} rows changed) - review the diff before committing")
        return 0

    print()
    for kind in KINDS:
        bad, good = per_kind[kind]
        if good + bad:
            print(f"{kind:17} {good:3} pass  {bad:3} fail")
    print(f"\n{'OK' if not failures else 'FAILED'}: {failures} mismatching row(s) of "
          f"{sum(sum(v) for v in per_kind.values())}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
