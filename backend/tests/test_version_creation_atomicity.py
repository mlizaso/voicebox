"""Version creation/default selection is transaction and acknowledgement atomic."""

import wave

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend import config
from backend.database import Base, Generation, GenerationVersion, VoiceProfile
from backend.services import versions


def _database(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'versions.db'}")
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()
    db.add(VoiceProfile(id="profile", name="Narrator", voice_type="cloned"))
    db.add(
        Generation(
            id="generation",
            profile_id="profile",
            text="Versioned audio",
            language="es",
            audio_path="generations/old.wav",
            status="completed",
        )
    )
    db.add(
        GenerationVersion(
            id="old",
            generation_id="generation",
            label="old",
            audio_path="generations/old.wav",
            is_default=True,
        )
    )
    db.commit()
    return db


def test_default_version_creation_updates_parent_in_one_commit(monkeypatch, tmp_path):
    db = _database(tmp_path)
    commit_calls = 0
    real_commit = db.commit

    def counted_commit():
        nonlocal commit_calls
        commit_calls += 1
        return real_commit()

    monkeypatch.setattr(db, "commit", counted_commit)

    created = versions.create_version(
        generation_id="generation",
        label="processed",
        audio_path="generations/processed.wav",
        db=db,
        is_default=True,
    )

    assert commit_calls == 1
    assert created.is_default is True
    assert db.query(Generation).filter_by(id="generation").one().audio_path == ("generations/processed.wav")
    defaults = db.query(GenerationVersion).filter_by(generation_id="generation", is_default=True).all()
    assert [version.id for version in defaults] == [created.id]
    db.close()


def test_default_version_creation_accepts_commit_then_refresh_failure(monkeypatch, tmp_path):
    db = _database(tmp_path)
    real_refresh = db.refresh

    def fail_refresh(instance, *args, **kwargs):
        if isinstance(instance, GenerationVersion) and instance.id != "old":
            raise RuntimeError("connection failed after durable commit")
        return real_refresh(instance, *args, **kwargs)

    monkeypatch.setattr(db, "refresh", fail_refresh)

    created = versions.create_version(
        generation_id="generation",
        label="processed",
        audio_path="generations/processed.wav",
        db=db,
        is_default=True,
    )

    assert created.label == "processed"
    fresh = sessionmaker(bind=db.get_bind())()
    durable = fresh.query(GenerationVersion).filter_by(id=created.id).one()
    assert durable.is_default is True
    assert fresh.query(Generation).filter_by(id="generation").one().audio_path == ("generations/processed.wav")
    assert fresh.query(GenerationVersion).filter_by(generation_id="generation", is_default=True).count() == 1
    fresh.close()
    db.close()


def test_set_default_updates_flags_and_parent_in_one_commit(monkeypatch, tmp_path):
    db = _database(tmp_path)
    db.add(
        GenerationVersion(
            id="new",
            generation_id="generation",
            label="new",
            audio_path="generations/new.wav",
            is_default=False,
        )
    )
    db.commit()

    commit_calls = 0
    real_commit = db.commit

    def counted_commit():
        nonlocal commit_calls
        commit_calls += 1
        return real_commit()

    monkeypatch.setattr(db, "commit", counted_commit)

    selected = versions.set_default_version("new", db)

    assert selected is not None
    assert commit_calls == 1
    assert selected.is_default is True
    assert db.query(GenerationVersion).filter_by(id="old").one().is_default is False
    assert db.query(Generation).filter_by(id="generation").one().audio_path == "generations/new.wav"
    db.close()


def test_set_default_accepts_commit_then_refresh_failure(monkeypatch, tmp_path):
    db = _database(tmp_path)
    db.add(
        GenerationVersion(
            id="new",
            generation_id="generation",
            label="new",
            audio_path="generations/new.wav",
            is_default=False,
        )
    )
    db.commit()
    monkeypatch.setattr(
        db,
        "refresh",
        lambda _row: (_ for _ in ()).throw(RuntimeError("connection failed while refreshing committed default")),
    )

    selected = versions.set_default_version("new", db)

    assert selected is not None
    assert selected.id == "new"
    assert selected.is_default is True
    fresh = sessionmaker(bind=db.get_bind())()
    assert fresh.query(Generation).filter_by(id="generation").one().audio_path == "generations/new.wav"
    defaults = fresh.query(GenerationVersion).filter_by(generation_id="generation", is_default=True).all()
    assert [version.id for version in defaults] == ["new"]
    fresh.close()
    db.close()


@pytest.mark.parametrize("create_default", [False, True])
def test_switching_default_preserves_and_can_reselect_an_unversioned_take(tmp_path, monkeypatch, create_default):
    db = _database(tmp_path)
    monkeypatch.setattr(config, "_data_dir", tmp_path)
    generations = config.get_generations_dir()
    for filename, seconds in [("old.wav", 1), ("effect.wav", 2), ("retry.wav", 3)]:
        with wave.open(str(generations / filename), "wb") as recording:
            recording.setparams((1, 2, 8_000, 0, "NONE", ""))
            recording.writeframes(bytes(16_000 * seconds))
    retry_bytes = (generations / "retry.wav").read_bytes()
    generation = db.get(Generation, "generation")
    generation.audio_path = "generations/retry.wav"
    generation.duration = 3.0
    db.commit()

    if create_default:
        selected = versions.create_version("generation", "processed", "generations/effect.wav", db, is_default=True)
    else:
        selected = versions.set_default_version("old", db)

    assert generation.audio_path == selected.audio_path
    assert generation.duration == (2.0 if create_default else 1.0)
    saved = db.query(GenerationVersion).filter_by(audio_path="generations/retry.wav").one()
    assert saved.is_default is False
    assert versions.set_default_version(saved.id, db).is_default
    assert generation.audio_path == "generations/retry.wav"
    assert generation.duration == 3.0
    assert (generations / "retry.wav").read_bytes() == retry_bytes
    db.close()


@pytest.mark.parametrize("marked_default", [False, True])
def test_legacy_version_selection_without_a_generation_audio_path(tmp_path, marked_default):
    db = _database(tmp_path)
    db.get(Generation, "generation").audio_path = None
    db.get(GenerationVersion, "old").is_default = marked_default
    db.commit()

    assert versions.get_default_version("generation", db).id == "old"
    assert versions.list_versions("generation", db)[0].is_default is marked_default
    db.close()


def test_default_selection_reloads_a_stale_parent_under_the_writer_lock(tmp_path, monkeypatch):
    db = _database(tmp_path)
    monkeypatch.setattr(config, "_data_dir", tmp_path)
    media = config.get_generations_dir() / "retry.wav"
    media.write_bytes(b"retry")
    stale = db.get(Generation, "generation")
    assert stale.audio_path == "generations/old.wav"
    with sessionmaker(bind=db.get_bind())() as other:
        other.get(Generation, "generation").audio_path = "generations/retry.wav"
        other.commit()

    versions.set_default_version("old", db)

    with sessionmaker(bind=db.get_bind())() as other:
        assert other.get(Generation, "generation").audio_path == "generations/old.wav"
        assert other.query(GenerationVersion).filter_by(audio_path="generations/retry.wav").count() == 1
    db.close()
