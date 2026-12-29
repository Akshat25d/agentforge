from pathlib import Path

from alembic.config import Config
from sqlalchemy import create_engine, inspect

from alembic import command
from app.config import settings

BACKEND_DIR = Path(__file__).resolve().parents[1]


def alembic_config() -> Config:
    return Config(str(BACKEND_DIR / "alembic.ini"))


def test_migrations_build_the_tables_and_match_the_models(tmp_path, monkeypatch):
    url = f"sqlite:///{tmp_path / 'migration_test.db'}"
    monkeypatch.setattr(settings, "database_url", url)

    command.upgrade(alembic_config(), "head")
    tables = set(inspect(create_engine(url)).get_table_names())
    assert {"documents", "pages"} <= tables

    # Fails if someone changes a model but forgets to write a migration.
    command.check(alembic_config())

    command.downgrade(alembic_config(), "base")
    assert "documents" not in set(inspect(create_engine(url)).get_table_names())
