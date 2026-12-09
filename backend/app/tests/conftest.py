import pytest
from sqlalchemy import create_engine, event, Text, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy import __version__ as sa_version

# --- Deep monkey-patches for SQLite compatibility ---

from pgvector.sqlalchemy import Vector as _Vector
from sqlalchemy.dialects.postgresql import UUID as _PGSQL_UUID
from sqlalchemy.sql.type_api import TypeEngine
import uuid as _uuid

# Store originals
_Vector_ddl_compiler = _Vector().compile
try:
    _PGSQL_UUID_ddl_compiler = _PGSQL_UUID().compile
except Exception:
    _PGSQL_UUID_ddl_compiler = None


def _make_sqlite_compatible():
    """Replace type compilation so SQLite can handle pgvector and pg UUID types."""

    def vector_compile(element, compiler, **kw):
        return "BLOB"

    def uuid_compile(element, compiler, **kw):
        return "CHAR(36)"

    _Vector.compile = staticmethod(vector_compile)
    _PGSQL_UUID.compile = staticmethod(uuid_compile)

    # Also fix the load_dialect_impl for Vector
    _Vector.load_dialect_impl = staticmethod(lambda dialect: dialect.type_descriptor(Text()))

    # Fix UUID bind/result processors
    def bind_uuid(dialect):
        def process(value):
            if value is None:
                return value
            return str(value)
        return process

    def result_uuid(dialect, coltype):
        def process(value):
            if value is None:
                return value
            return _uuid.UUID(value)
        return process

    _PGSQL_UUID.bind_processor = staticmethod(bind_uuid)
    _PGSQL_UUID.result_processor = staticmethod(result_uuid)


_make_sqlite_compatible()

# Now safe to import app modules - import models so Base.metadata registers them
import tempfile
import os

from app.db.session import Base, get_db
from app.models import document  # noqa: F401 - registers models with Base.metadata
from app.main import app


@pytest.fixture(scope="function")
def db_engine():
    db_file = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    db_path = db_file.name
    db_file.close()
    db_url = f"sqlite:///{db_path}"
    engine = create_engine(db_url)
    Base.metadata.create_all(bind=engine)
    yield engine
    engine.dispose()
    os.unlink(db_path)


@pytest.fixture(scope="function")
def db_session(db_engine):
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=db_engine)

    def override_get_db():
        try:
            db = TestingSessionLocal()
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()
        app.dependency_overrides.clear()


@pytest.fixture
def test_client(db_session):
    from httpx import ASGITransport, AsyncClient

    transport = ASGITransport(app=app)
    return AsyncClient(transport=transport, base_url="http://test")


@pytest.fixture(autouse=True)
def configure_test_providers(monkeypatch):
    """Tests are offline by default; real provider calls must be explicitly mocked."""
    from app.core.config import settings
    from app.rag.embedding_service import reset_embedding_provider
    monkeypatch.setattr(settings, "EMBEDDING_PROVIDER", "mock")
    monkeypatch.setattr(settings, "LLM_PROVIDER", "openai")
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "")
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "")
    reset_embedding_provider()
    yield
    reset_embedding_provider()
