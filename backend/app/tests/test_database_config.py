from app.core.config import Settings


def test_legacy_postgresql_url_uses_installed_driver():
    assert Settings(DATABASE_URL="postgresql://user:pass@postgres:5432/test").DATABASE_URL == "postgresql+psycopg2://user:pass@postgres:5432/test"


def test_explicit_driver_unchanged():
    url = "postgresql+psycopg://user:pass@postgres:5432/test"
    assert Settings(DATABASE_URL=url).DATABASE_URL == url
