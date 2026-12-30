"""Check the saved Voicebox working copy offline, without importing the app or restoring files."""

import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILE = Path("voice-profile")
TRAINING = PROFILE / "finetuning/modes/training"
MODEL = PROFILE / "finetuning/fabian-regular-v2/model"


def local(relative):
    path = ROOT / relative
    if (
        Path(relative).is_absolute()
        or ".." in path.parts
        or any(part.startswith(".env") for part in path.parts)
        or path.resolve() != path
        or not path.is_file()
    ):
        raise ValueError(f"Missing or unsafe file {relative}")
    return path


def check(relative, expected):
    digest = hashlib.sha256()
    with local(relative).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"File differs from the save — {relative}")


def verify():
    state = json.loads(local("session_recovery/state.json").read_bytes())
    if state["project"] != "github.com/mlizaso/voicebox" or state["save"] != 6:
        raise ValueError("Unexpected project or save number")
    for relative, expected in state["sha256"].items():
        check(relative, expected)
    print("Saved code, listening files, samples and private archive match.")

    descriptors = PROFILE / "build/voices"
    names = {p.stem for p in (ROOT / descriptors).glob("*.json") if not p.name.startswith(".")}
    if names != set(state["voices"]):
        raise ValueError("The list of voices changed")
    for name, saved in state["voices"].items():
        voice = json.loads(local(descriptors / f"{name}.json").read_bytes())
        registration = json.loads(local(f"data/finetuned_voices/{saved['registration']}.json").read_bytes())
        if (
            voice["name"] != registration["name"]
            or voice["pause_scale"] != saved["pause_scale"]
            or voice["fine_tuned"]["preset_voice_id"] != registration["voice_id"]
            or voice["fine_tuned"]["manifest_sha256"] != registration["manifest_sha256"]
            or Path(registration["model_path"]) != ROOT / MODEL
        ):
            raise ValueError(f"Check the registration and model path for {name}")
    manifest = json.loads(local(MODEL / "voicebox_finetune.json").read_bytes())
    for name, expected in manifest["files"].items():
        check(MODEL / name, expected)
    print("Three voices and the shared model match.")

    counts = Counter()
    with local(TRAINING / "verified-diccion.jsonl").open(encoding="utf-8") as rows:
        for line in rows:
            row = json.loads(line)
            check(TRAINING / row["codec_path"], row["codec_sha256"])
            counts[row["split"]] += 1
    if counts != state["catalog"]["splits"]:
        raise ValueError("The training or validation count changed")
    print(f"Verified {sum(counts.values())} training and validation files.")
    if shutil.disk_usage(ROOT).free < 8 * 2**30:
        print("Under 8 GiB free. Postpone new training checkpoints until there is room.")


if __name__ == "__main__":
    try:
        verify()
    except (KeyError, OSError, ValueError, TypeError) as error:
        sys.exit(f"{error}. Preserve the working copy and reconcile changes before resuming.")
