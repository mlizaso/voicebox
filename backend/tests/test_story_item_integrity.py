"""Story-item identity and durable acknowledgement regressions."""

from __future__ import annotations

import asyncio
import wave
from pathlib import Path

import pytest
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend import models
from backend.database import Base, Generation, GenerationVersion, Story, StoryItem, VoiceProfile
from backend.services import stories


@pytest.fixture
def database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data_dir = tmp_path / "data"
    (data_dir / "generations").mkdir(parents=True)
    monkeypatch.setattr(stories.config, "_data_dir", data_dir)
    engine = create_engine(f"sqlite:///{data_dir / 'stories.db'}")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine)
    db = factory()
    try:
        yield db, factory
    finally:
        db.close()
        engine.dispose()


def _seed_story(db, *, duration: float = 10.0) -> None:
    db.add(VoiceProfile(id="profile", name="Narrator", voice_type="cloned"))
    db.add(Story(id="story", name="Story"))
    db.add(
        Generation(
            id="generation",
            profile_id="profile",
            text="Narration",
            language="en",
            audio_path="generations/generation.wav",
            duration=duration,
            status="completed",
        )
    )
    db.commit()


def _add_item(
    db,
    item_id: str,
    *,
    start_time_ms: int = 0,
    trim_start_ms: int = 0,
    trim_end_ms: int = 0,
) -> None:
    db.add(
        StoryItem(
            id=item_id,
            story_id="story",
            generation_id="generation",
            start_time_ms=start_time_ms,
            track=0,
            trim_start_ms=trim_start_ms,
            trim_end_ms=trim_end_ms,
            volume=1.0,
        )
    )
    db.commit()


def _fail_after_durable_commit(db, monkeypatch: pytest.MonkeyPatch) -> None:
    real_commit = db.commit

    def commit_then_raise() -> None:
        real_commit()
        raise RuntimeError("connection failed after commit")

    monkeypatch.setattr(db, "commit", commit_then_raise)


def _fail_refresh(db, monkeypatch: pytest.MonkeyPatch) -> None:
    def refresh_failure(_row) -> None:
        raise RuntimeError("refresh failed after commit")

    monkeypatch.setattr(db, "refresh", refresh_failure)


def test_story_mutation_models_use_story_item_identity() -> None:
    update = models.StoryItemUpdateTime(item_id="item", start_time_ms=100)
    reorder = models.StoryItemReorder(item_ids=["item"])
    assert update.item_id == "item"
    assert reorder.item_ids == ["item"]

    with pytest.raises(ValidationError):
        models.StoryItemUpdateTime(generation_id="generation", start_time_ms=100)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        models.StoryItemReorder(generation_ids=["generation"])  # type: ignore[call-arg]


def test_batch_time_update_addresses_duplicate_generation_clips_by_item_id(database) -> None:
    db, _factory = database
    _seed_story(db)
    _add_item(db, "first", start_time_ms=0)
    _add_item(db, "second", start_time_ms=1_000)

    request = models.StoryItemBatchUpdate(
        updates=[
            models.StoryItemUpdateTime(item_id="first", start_time_ms=2_000),
            models.StoryItemUpdateTime(item_id="second", start_time_ms=3_000),
        ]
    )
    assert asyncio.run(stories.update_story_item_times("story", request, db))

    rows = {row.id: row.start_time_ms for row in db.query(StoryItem).all()}
    assert rows == {"first": 2_000, "second": 3_000}


def test_batch_time_update_rejects_duplicate_item_ids_without_mutation(database) -> None:
    db, _factory = database
    _seed_story(db)
    _add_item(db, "first", start_time_ms=100)

    request = models.StoryItemBatchUpdate(
        updates=[
            models.StoryItemUpdateTime(item_id="first", start_time_ms=2_000),
            models.StoryItemUpdateTime(item_id="first", start_time_ms=3_000),
        ]
    )
    assert not asyncio.run(stories.update_story_item_times("story", request, db))
    assert db.query(StoryItem).filter_by(id="first").one().start_time_ms == 100


def test_reorder_preserves_duplicate_generation_clips_and_uses_trimmed_durations(database) -> None:
    db, _factory = database
    _seed_story(db)
    _add_item(db, "first", trim_end_ms=6_000)
    _add_item(db, "second", start_time_ms=5_000, trim_start_ms=4_000)

    result = asyncio.run(stories.reorder_story_items("story", ["second", "first"], db))

    assert result is not None
    assert [item.id for item in result] == ["second", "first"]
    assert [item.start_time_ms for item in result] == [0, 6_200]
    assert db.query(StoryItem).filter_by(id="second").one().start_time_ms == 0
    assert db.query(StoryItem).filter_by(id="first").one().start_time_ms == 6_200


@pytest.mark.parametrize(
    ("trim_start_ms", "trim_end_ms", "split_at_ms", "expected_start_ms"),
    [(0, 0, None, 10_200), (1_000, 5_000, None, 4_200), (0, 0, 4_000, 10_200), (1_000, 5_000, 2_000, 4_200)],
)
def test_add_item_uses_trimmed_end_on_its_track(
    database, trim_start_ms, trim_end_ms, split_at_ms, expected_start_ms
) -> None:
    db, factory = database
    _seed_story(db)
    _add_item(db, "first", trim_start_ms=trim_start_ms, trim_end_ms=trim_end_ms)
    if split_at_ms is not None:
        split = asyncio.run(
            stories.split_story_item("story", "first", models.StoryItemSplit(split_time_ms=split_at_ms), db)
        )
        assert split is not None
    _add_item(db, "other-track", start_time_ms=50_000)
    db.query(StoryItem).filter_by(id="other-track").one().track = 1
    db.add(
        Generation(
            id="next-generation",
            profile_id="profile",
            text="Next narration",
            language="en",
            audio_path="generations/next.wav",
            duration=2.0,
            status="completed",
        )
    )
    (stories.config.get_data_dir() / "generations" / "next.wav").write_bytes(b"audio")
    db.commit()

    result = asyncio.run(
        stories.add_item_to_story("story", models.StoryItemCreate(generation_id="next-generation"), db)
    )

    assert result is not None
    assert result.start_time_ms == expected_start_ms
    with factory() as reader:
        added = reader.query(StoryItem).filter_by(id=result.id).one()
        assert added.start_time_ms == expected_start_ms
        assert added.track == 0
        assert reader.query(StoryItem).filter_by(id="other-track").one().start_time_ms == 50_000


@pytest.mark.parametrize(
    ("status", "audio_path", "duration"),
    [
        ("generating", "generations/generation.wav", 10.0),
        ("failed", "generations/generation.wav", 10.0),
        ("completed", "", 10.0),
        ("completed", None, 10.0),
        ("completed", "generations/missing.wav", 10.0),
        ("completed", "generations", 10.0),
        ("completed", "generations/generation.wav", None),
        ("completed", "generations/generation.wav", 0.0),
        ("completed", "generations/generation.wav", -1.0),
        ("completed", "generations/generation.wav", float("inf")),
        ("completed", "generations/generation.wav", float("nan")),
    ],
)
def test_add_item_rejects_unusable_generation_without_committing(
    database,
    status: str,
    audio_path: str | None,
    duration: float | None,
) -> None:
    db, _factory = database
    _seed_story(db)
    generation = db.query(Generation).filter_by(id="generation").one()
    generation.status = status
    generation.audio_path = audio_path
    generation.duration = duration
    db.commit()

    response = asyncio.run(
        stories.add_item_to_story(
            "story",
            models.StoryItemCreate(generation_id="generation"),
            db,
        )
    )

    assert response is None
    assert db.query(StoryItem).count() == 0


def test_story_bounds_include_the_entire_clip_on_add_and_duplicate(database):
    db, _factory = database
    _seed_story(db)
    (stories.config.get_generations_dir() / "generation.wav").write_bytes(b"audio")
    latest = models.STORY_MAX_TIMELINE_MS - 10_000
    request = models.StoryItemCreate(generation_id="generation", start_time_ms=latest + 1)
    assert asyncio.run(stories.add_item_to_story("story", request, db)) is None
    # The duplicate follows a 10-second clip and a 200 ms gap, missing the limit by 1 ms.
    request.start_time_ms = latest - 10_000 - 200 + 1
    item = asyncio.run(stories.add_item_to_story("story", request, db))
    assert item is not None
    assert asyncio.run(stories.duplicate_story_item("story", item.id, db)) is None
    assert db.query(StoryItem).count() == 1


def test_story_bounds_use_the_trimmed_end_and_reject_a_whole_invalid_batch(database):
    db, factory = database
    _seed_story(db)
    _add_item(db, "first")
    _add_item(db, "last", trim_start_ms=1_000, trim_end_ms=2_000)
    latest = models.STORY_MAX_TIMELINE_MS - 7_000
    move = models.StoryItemMove(start_time_ms=latest, track=0)
    assert asyncio.run(stories.move_story_item("story", "last", move, db)) is not None
    move.start_time_ms += 1
    assert asyncio.run(stories.move_story_item("story", "last", move, db)) is None
    trim = models.StoryItemTrim(trim_start_ms=1_000, trim_end_ms=1_999)
    assert asyncio.run(stories.trim_story_item("story", "last", trim, db)) is None
    batch = models.StoryItemBatchUpdate(
        updates=[
            models.StoryItemUpdateTime(item_id="first", start_time_ms=20),
            models.StoryItemUpdateTime(item_id="last", start_time_ms=latest + 1),
        ]
    )
    assert not asyncio.run(stories.update_story_item_times("story", batch, db))
    with factory() as reader:
        assert reader.get(StoryItem, "first").start_time_ms == 0
        last = reader.get(StoryItem, "last")
        assert (last.start_time_ms, last.trim_end_ms) == (latest, 2_000)


def test_pinned_story_edits_use_the_chosen_recordings_duration(database):
    db, _factory = database
    _seed_story(db, duration=2.0)
    _add_item(db, "clip")
    audio_dir = stories.config.get_generations_dir()
    for filename, seconds in [("generation.wav", 2), ("pinned.wav", 5)]:
        with wave.open(str(audio_dir / filename), "wb") as audio:
            audio.setparams((1, 2, 8_000, 0, "NONE", ""))
            audio.writeframes(bytes(16_000 * seconds))
    (audio_dir / "also-pinned.wav").hardlink_to(audio_dir / "pinned.wav")
    db.add(GenerationVersion(id="long", generation_id="generation", label="long", audio_path="generations/pinned.wav"))
    db.add(
        Generation(
            id="next",
            profile_id="profile",
            text="Next",
            audio_path="generations/generation.wav",
            duration=2,
            status="completed",
        )
    )
    db.commit()

    move = models.StoryItemMove(start_time_ms=models.STORY_MAX_TIMELINE_MS - 2_000, track=0)
    assert asyncio.run(stories.move_story_item("story", "clip", move, db)) is not None
    version = models.StoryItemVersionUpdate(version_id="long")
    assert asyncio.run(stories.set_story_item_version("story", "clip", version, db)) is None
    move.start_time_ms = 0
    assert asyncio.run(stories.move_story_item("story", "clip", move, db)) is not None
    pin = asyncio.run(stories.set_story_item_version("story", "clip", version, db))
    assert pin.duration == 5.0
    assert asyncio.run(stories.get_story("story", db)).items[0].duration == 5.0
    appended = asyncio.run(stories.add_item_to_story("story", models.StoryItemCreate(generation_id="next"), db))
    assert appended.start_time_ms == 5_200
    duplicate = asyncio.run(stories.duplicate_story_item("story", "clip", db))
    assert duplicate.start_time_ms == 5_200
    reordered = asyncio.run(stories.reorder_story_items("story", [duplicate.id, "clip", appended.id], db))
    assert [item.start_time_ms for item in reordered] == [0, 5_200, 10_400]

    trim = models.StoryItemTrim(trim_start_ms=2_100, trim_end_ms=400)
    assert asyncio.run(stories.trim_story_item("story", "clip", trim, db)) is not None
    assert (
        asyncio.run(stories.set_story_item_version("story", "clip", models.StoryItemVersionUpdate(version_id=None), db))
        is None
    )
    assert db.get(StoryItem, "clip").version_id == "long"
    split = asyncio.run(stories.split_story_item("story", "clip", models.StoryItemSplit(split_time_ms=2_200), db))
    assert [(item.trim_start_ms, item.trim_end_ms) for item in split] == [(2_100, 700), (4_300, 400)]
    assert [item.start_time_ms for item in split] == [5_200, 7_400]


def test_missing_story_pin_cannot_use_unrelated_default_audio(database):
    db, _factory = database
    _seed_story(db)
    _add_item(db, "clip")
    db.get(StoryItem, "clip").version_id = "missing"
    db.commit()

    detail = asyncio.run(stories.get_story("story", db)).items[0]
    assert detail.version_id == "missing"
    assert detail.audio_path == ""
    assert detail.duration == 0
    assert asyncio.run(stories.duplicate_story_item("story", "clip", db)) is None


@pytest.mark.parametrize("failure", [_fail_after_durable_commit, _fail_refresh])
def test_create_story_returns_exact_durable_row_after_ambiguous_ack(database, monkeypatch, failure) -> None:
    db, factory = database
    failure(db, monkeypatch)

    response = asyncio.run(stories.create_story(models.StoryCreate(name="Durable", description="Exact"), db))

    with factory() as fresh:
        durable = fresh.query(Story).filter_by(id=response.id).one()
        assert durable.name == "Durable"
        assert durable.description == "Exact"
        assert fresh.query(Story).count() == 1
    assert response.item_count == 0


@pytest.mark.parametrize("failure", [_fail_after_durable_commit, _fail_refresh])
def test_split_returns_exact_durable_items_after_ambiguous_ack(database, monkeypatch, failure) -> None:
    db, factory = database
    _seed_story(db)
    _add_item(db, "original", start_time_ms=1_000, trim_start_ms=1_000, trim_end_ms=1_000)
    failure(db, monkeypatch)

    response = asyncio.run(
        stories.split_story_item(
            "story",
            "original",
            models.StoryItemSplit(split_time_ms=3_000),
            db,
        )
    )

    assert response is not None
    assert response[0].id == "original"
    assert response[1].id != "original"
    with factory() as fresh:
        rows = fresh.query(StoryItem).order_by(StoryItem.start_time_ms).all()
        assert len(rows) == 2
        assert rows[0].id == "original"
        assert rows[0].trim_start_ms == 1_000
        assert rows[0].trim_end_ms == 6_000
        assert rows[1].id == response[1].id
        assert rows[1].start_time_ms == 4_000
        assert rows[1].trim_start_ms == 4_000
        assert rows[1].trim_end_ms == 1_000


@pytest.mark.parametrize("failure", [_fail_after_durable_commit, _fail_refresh])
def test_duplicate_returns_exact_durable_item_after_ambiguous_ack(database, monkeypatch, failure) -> None:
    db, factory = database
    _seed_story(db)
    _add_item(db, "original", start_time_ms=1_000, trim_start_ms=1_000, trim_end_ms=2_000)
    failure(db, monkeypatch)

    response = asyncio.run(stories.duplicate_story_item("story", "original", db))

    assert response is not None
    assert response.id != "original"
    with factory() as fresh:
        rows = fresh.query(StoryItem).order_by(StoryItem.start_time_ms).all()
        assert len(rows) == 2
        duplicate = next(row for row in rows if row.id == response.id)
        assert duplicate.generation_id == "generation"
        assert duplicate.start_time_ms == 8_200
        assert duplicate.trim_start_ms == 1_000
        assert duplicate.trim_end_ms == 2_000
