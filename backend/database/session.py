"""Engine creation, initialization, and session management."""

import logging
import uuid

from sqlalchemy import create_engine, event
from sqlalchemy.orm import ORMExecuteState, sessionmaker

from .. import config
from .migrations import run_migrations
from .models import (
    AudioChannel,
    Base,
    EffectPreset,
    Generation,
    GenerationVersion,
    ProfileChannelMapping,
    VoiceProfile,
)
from .seed import backfill_generation_versions, seed_builtin_presets

logger = logging.getLogger(__name__)

# Initialized by init_db()
engine = None
SessionLocal = None
_db_path = None


def _active_profiles(state: ORMExecuteState) -> None:
    """Hide retired voices from profile lookups, preserving history joins and sample ownership."""
    if not state.is_select or state.is_column_load or state.is_relationship_load:
        return
    if state.bind_mapper is not VoiceProfile.__mapper__ or state.session.info.get("include_retired"):
        return
    columns = getattr(state.statement, "column_descriptions", ())
    if columns and columns[0].get("expr") is VoiceProfile:
        state.statement = state.statement.where(VoiceProfile.retired_at.is_(None))


def init_db() -> None:
    """Initialize the database engine, run migrations, create tables, and seed data."""
    global engine, SessionLocal, _db_path

    config.initialize_data_permissions()
    _db_path = config.get_db_path()

    engine = create_engine(
        f"sqlite:///{_db_path}",
        connect_args={"check_same_thread": False},
    )

    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    event.listen(SessionLocal, "do_orm_execute", _active_profiles)

    run_migrations(engine)
    Base.metadata.create_all(bind=engine)

    # Create default audio channel if it doesn't exist
    db = SessionLocal()
    try:
        default_channel = db.query(AudioChannel).filter(AudioChannel.is_default).first()
        if not default_channel:
            default_channel = AudioChannel(
                id=str(uuid.uuid4()),
                name="Default",
                is_default=True,
            )
            db.add(default_channel)

            for profile in db.query(VoiceProfile).all():
                db.add(
                    ProfileChannelMapping(
                        profile_id=profile.id,
                        channel_id=default_channel.id,
                    )
                )
            db.commit()
    finally:
        db.close()

    backfill_generation_versions(SessionLocal, Generation, GenerationVersion)
    seed_builtin_presets(SessionLocal, EffectPreset)
    config.repair_data_permissions()


def get_db():
    """Yield a database session (FastAPI dependency)."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
