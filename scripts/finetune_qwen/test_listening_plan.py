import json

import pytest

from scripts.finetune_qwen import listening_plan


def _report(path, voice, *issues):
    data = {
        "schema": "voicebox-listening-v1",
        "voice": voice,
        "priorities": [
            {"kind": kind, "word": word, "phrases": phrases, "unresolved": unresolved}
            for kind, word, phrases, unresolved in issues
        ],
        "cases": [{"text": "private text", "takes": [{"audio": "generated.wav"}]}],
    }
    path.write_text(json.dumps(data))
    return path


def test_cli_ranks_pending_then_recurrent_per_voice_without_copying_private_cases(tmp_path, capsys):
    a = _report(tmp_path / "a", "one", ("stress", "Pu\u0301blico", 2, 1), ("delivery", "", 8, 0))
    copy = tmp_path / "copy"
    copy.write_text(json.dumps(json.loads(a.read_text()), sort_keys=True, indent=2))
    b = _report(tmp_path / "b", "one", ("stress", "PÚBLICO", 1, 1), ("omission", "muy", 3, 0))
    c = _report(tmp_path / "c", "two", ("stress", "público", 4, 1))
    listening_plan.main([str(path) for path in (a, b, c, a, copy)])
    output = capsys.readouterr().out
    assert "private text" not in output
    assert "generated.wav" not in output
    plan = json.loads(output)
    assert plan["schema"] == "voicebox-listening-plan-v1"
    assert plan["reports"] == 3
    assert plan["corpus_sha256"] is None
    rows = plan["priorities"]
    assert all(row["originals"] == [] for row in rows)
    assert [(r["voice"], r["kind"], r["word"], r["phrases"], r["unresolved"]) for r in rows] == [
        ("one", "stress", "público", 3, 2),
        ("two", "stress", "público", 4, 1),
        ("one", "delivery", "", 8, 0),
        ("one", "omission", "muy", 3, 0),
    ]


def test_originals_only_match_exact_training_tokens_once_per_clip(tmp_path, monkeypatch):
    path = _report(tmp_path / "report", "one", ("stress", "público", 1, 1), ("tilde", "año", 2, 1))
    texts = ["Publicó publicaciones. Ano, años.", "¡PU\u0301BLICO! Público.", "AÑO.", "Año.", "Año.", "Año."]
    rows = {
        "train": [{"id": str(i), "text": text, "split": "train"} for i, text in enumerate(texts)],
        "validation": [{"id": "held-out", "text": "público", "split": "validation"}],
        "test": [{"id": "final", "text": "público", "split": "test"}],
    }

    def verified(corpus):
        assert corpus == tmp_path
        return rows, {"sha256": "verified-corpus"}

    monkeypatch.setattr(listening_plan, "load_verified_corpus", verified)
    plan = listening_plan.build_plan([path], tmp_path)
    assert plan["corpus_sha256"] == "verified-corpus"
    matches = {r["word"]: r["originals"] for r in plan["priorities"]}
    assert matches["público"] == [{"id": "1", "split": "train"}]
    assert matches["año"] == [{"id": rid, "split": "train"} for rid in ("2", "3", "4")]


def test_rejects_unverified_corpus_and_bad_reports(tmp_path):
    path = _report(tmp_path / "report", "one", ("stress", "sí", 1, 0))
    with pytest.raises(FileNotFoundError, match=r"summary\.json"):
        listening_plan.build_plan([path], tmp_path)
    _report(path, "one", ("stress", "sí", 1, 2))
    with pytest.raises(ValueError, match="priority"):
        listening_plan.build_plan([path])
    path.write_text("{}")
    with pytest.raises(ValueError, match="voicebox-listening-v1"):
        listening_plan.build_plan([path])
