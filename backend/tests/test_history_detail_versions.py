"""Regression coverage for version metadata on history detail responses."""

import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from fastapi import FastAPI
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from starlette.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from backend.database import Base, Generation, GenerationVersion, VoiceProfile, get_db


def _load_history_router():
    """Import the router without constructing the production application."""
    from backend.routes.history import router

    return router


def test_http_route_modules_do_not_import_application_composition_root():
    """Domain routers stay importable without the application composition root."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import backend.routes.history, backend.routes.profiles, backend.routes.stories; "
                "assert 'backend.app' not in sys.modules"
            ),
        ],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.fixture
def client(tmp_path):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'history.db'}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=engine)
    testing_session_local = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    session = testing_session_local()
    session.add(VoiceProfile(id="profile-1", name="Test Profile"))
    session.add_all(
        [
            Generation(
                id="generation-1",
                profile_id="profile-1",
                text="Versioned generation",
                language="en",
                audio_path="generations/processed.wav",
                max_chunk_chars=345,
                crossfade_ms=0,
                normalize_audio=False,
                source="personality_speak",
                status="completed",
            ),
            Generation(
                id="generation-without-versions",
                profile_id="profile-1",
                text="Unversioned generation",
                language="en",
                audio_path="generations/plain.wav",
                status="completed",
            ),
        ]
    )
    created = datetime(2026, 1, 2, 3, 4, 5)
    session.add_all(
        [
            GenerationVersion(
                id="version-original",
                generation_id="generation-1",
                label="original",
                audio_path="generations/original.wav",
                effects_chain=None,
                is_default=False,
                created_at=created,
            ),
            GenerationVersion(
                id="version-processed",
                generation_id="generation-1",
                label="processed",
                audio_path="generations/processed.wav",
                effects_chain='[{"type":"gain","params":{"gain_db":-1.0}}]',
                source_version_id="version-original",
                is_default=True,
                created_at=created + timedelta(seconds=1),
            ),
        ]
    )
    session.commit()
    session.close()

    app = FastAPI()
    app.include_router(_load_history_router())

    def override_get_db():
        db = testing_session_local()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client


@pytest.mark.parametrize(("field", "value"), [("limit", 0), ("limit", 101), ("offset", -1)])
def test_history_rejects_invalid_pagination_as_a_query_error(client, field, value):
    response = client.get("/history", params={field: value})

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["query", field]


def test_history_offset_beyond_sqlite_integer_range_returns_empty_filtered_page(client):
    response = client.get("/history", params={"search": "Unversioned", "offset": 2**63})

    assert response.status_code == 200
    assert response.json() == {"items": [], "total": 1}


def test_history_detail_includes_ordered_versions_and_active_id(client):
    response = client.get("/history/generation-1")

    assert response.status_code == 200
    body = response.json()
    assert [version["id"] for version in body["versions"]] == [
        "version-original",
        "version-processed",
    ]
    assert [version["label"] for version in body["versions"]] == [
        "original",
        "processed",
    ]
    assert body["versions"][1]["effects_chain"] == [
        {
            "type": "gain",
            "enabled": True,
            "params": {"gain_db": -1.0},
        }
    ]
    assert body["versions"][1]["source_version_id"] == "version-original"
    assert body["active_version_id"] == "version-processed"


def test_history_list_and_detail_preserve_the_same_replay_settings(client):
    detail = client.get("/history/generation-1").json()
    listed = next(row for row in client.get("/history").json()["items"] if row["id"] == detail["id"])

    assert detail["max_chunk_chars"] == 345
    assert detail["crossfade_ms"] == 0
    assert detail["normalize_audio"] is False
    assert detail["source"] == "personality_speak"
    assert detail == listed


def test_history_detail_without_versions_keeps_optional_fields_empty(client):
    response = client.get("/history/generation-without-versions")

    assert response.status_code == 200
    assert response.json()["versions"] is None
    assert response.json()["active_version_id"] is None
