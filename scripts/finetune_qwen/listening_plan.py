"""Rank Spanish listening prompts and optionally locate verified training originals."""

import argparse
import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path

from .corpus import WORD
from .data import load_verified_corpus


def _fold(text: str) -> str:
    # The WER normalizer deliberately removes distinctions like público / publicó.
    return unicodedata.normalize("NFC", text.casefold())


def build_plan(reports: list[Path], corpus: Path | None = None) -> dict:
    seen = set()
    phrases, unresolved = Counter(), Counter()
    for path in reports:
        report = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(report, dict) or report.get("schema") != "voicebox-listening-v1":
            raise ValueError(f"Expected a voicebox-listening-v1 report at {path}")
        voice = report.get("voice")
        if not isinstance(voice, str) or not voice.strip() or not isinstance(report.get("priorities"), list):
            raise ValueError(f"Missing voice or priorities in {path}")
        digest = hashlib.sha256(json.dumps(report, sort_keys=True).encode()).digest()
        if digest in seen:
            continue
        seen.add(digest)
        for issue in report["priorities"]:
            if not isinstance(issue, dict):
                raise ValueError(f"Invalid listening priority in {path}")
            kind, word = issue.get("kind"), issue.get("word")
            count, pending = issue.get("phrases"), issue.get("unresolved")
            if (
                not isinstance(kind, str)
                or not kind.strip()
                or not isinstance(word, str)
                or type(count) is not int
                or type(pending) is not int
                or not (count > 0 and 0 <= pending <= count)
            ):
                raise ValueError(f"Invalid listening priority in {path}")
            key = voice, kind, _fold(word.strip())
            phrases[key] += count
            unresolved[key] += pending

    originals = {word: [] for _, _, word in phrases}
    corpus_sha256 = None
    if corpus is not None:
        splits, identity = load_verified_corpus(corpus)
        corpus_sha256 = identity["sha256"]
        for row in splits["train"]:
            for word in set(WORD.findall(_fold(row["text"]))) & originals.keys():
                if len(originals[word]) < 3:
                    originals[word].append({"id": row["id"], "split": row["split"]})

    return {
        "schema": "voicebox-listening-plan-v1",
        "purpose": "Human listening prompts only. Never use generated takes or ASR flags as training labels.",
        "reports": len(seen),
        "corpus_sha256": corpus_sha256,
        "priorities": [
            {
                "voice": voice,
                "kind": kind,
                "word": word,
                "phrases": phrases[voice, kind, word],
                "unresolved": unresolved[voice, kind, word],
                "originals": originals[word],
            }
            for voice, kind, word in sorted(phrases, key=lambda key: (-unresolved[key], -phrases[key], key))
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path, metavar="REPORT")
    parser.add_argument("--corpus", type=Path, help="Verified and encoded original recordings")
    args = parser.parse_args(argv)
    try:
        plan = build_plan(args.reports, args.corpus)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(plan, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
