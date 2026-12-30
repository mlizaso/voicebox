"""Retiring a narrator preserves recordings and their original attribution."""

from datetime import datetime

import pytest
from sqlalchemy import create_engine, text

from backend import config
from backend.database import Generation, ProfileSample, VoiceProfile, session
from backend.database.migrations import run_migrations
from backend.models import HistoryQuery
from backend.services import history, profiles


def test_retirement_migration_keeps_existing_profiles_active(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'legacy.db'}")
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE profiles (id VARCHAR PRIMARY KEY, name VARCHAR)"))
        conn.execute(text("INSERT INTO profiles VALUES ('a', 'Existing')"))
    run_migrations(engine)
    run_migrations(engine)
    with engine.connect() as conn:
        assert conn.execute(text("SELECT name, retired_at FROM profiles")).one() == ("Existing", None)
    engine.dispose()


@pytest.mark.asyncio
async def test_retired_profile_only_visible_in_history_and_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "_data_dir", tmp_path / "data")
    monkeypatch.delenv("VOICEBOX_SHARED_GENERATIONS", raising=False)
    for attr in ("engine", "SessionLocal", "_db_path"):
        monkeypatch.setattr(session, attr, None)
    session.init_db()
    try:
        with session.SessionLocal() as db:
            db.add(VoiceProfile(id="a", name="Previous", retired_at=datetime.utcnow()))
            db.add(VoiceProfile(id="b", name="Current"))
            db.add(Generation(profile_id="a", text="Una prueba.", language="es"))
            db.commit()
        with session.SessionLocal() as db:
            assert [p.id for p in await profiles.list_profiles(db)] == ["b"]
            assert await profiles.get_profile("a", db) is None
            assert profiles.get_profile_orm_by_name_or_id("Previous", db) is None
            result = await history.list_generations(HistoryQuery(), db)
            assert result.total == 1
            assert result.items[0].profile_name == "Previous"
            assert result.items[0].profile_id == "a"
        with session.SessionLocal(info={"include_retired": True}) as db:
            audio = config.get_profiles_dir() / "reference.wav"
            audio.write_bytes(b"reference")
            db.add(
                ProfileSample(profile_id="a", ordinal=0, audio_path="profiles/reference.wav", reference_text="Hola.")
            )
            db.commit()
            binding = profiles.compute_profile_voice_binding_sha256("a", db)
            keys, _ = profiles._exact_voice_snapshot_owners(db, config.get_data_dir() / "exact_voice_snapshots")
            assert profiles._raw_exact_snapshot_key(binding) in keys
    finally:
        session.engine.dispose()
