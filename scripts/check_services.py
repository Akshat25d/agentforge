"""Connects to Postgres, Qdrant and Redis and prints their versions."""

import os

import httpx
import psycopg
import redis
from dotenv import load_dotenv

load_dotenv()


def check_postgres() -> str:
    # SQLAlchemy-style URLs contain "+psycopg"; psycopg itself does not want it.
    url = os.environ["DATABASE_URL"].replace("+psycopg", "")
    with psycopg.connect(url, connect_timeout=5) as conn:
        row = conn.execute("SELECT version()").fetchone()
    return row[0].split(",")[0]


def check_qdrant() -> str:
    url = os.environ.get("QDRANT_URL", "http://localhost:6333")
    return "version " + httpx.get(url, timeout=5).json()["version"]


def check_redis() -> str:
    url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
    return "version " + redis.from_url(url, socket_timeout=5).info()["redis_version"]


if __name__ == "__main__":
    checks = {"Postgres": check_postgres, "Qdrant": check_qdrant, "Redis": check_redis}
    for name, check in checks.items():
        try:
            print(f"OK    {name}: {check()}")
        except Exception as error:  # noqa: BLE001
            print(f"FAIL  {name}: {error}")