"""Connection to the Postgres database started by docker-compose.yml.

Run this file directly to test the connection:  python -m rag.db
"""

import os

import numpy as np
import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector

from rag.config import PROJECT_DIR


def connect() -> psycopg.Connection:
    """Open a connection with the POSTGRES_* settings from .env, with pgvector's vector type registered."""
    load_dotenv(PROJECT_DIR / ".env")
    missing = [n for n in ("POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB") if not os.environ.get(n, "").strip()]
    if missing:
        raise RuntimeError(f"set {', '.join(missing)} in {PROJECT_DIR / '.env'} (see .env.example)")
    conn = psycopg.connect(
        # 127.0.0.1 rather than "localhost": the port is published on IPv4 only (see docker-compose.yml).
        host=os.environ.get("POSTGRES_HOST", "").strip() or "127.0.0.1",
        port=int(os.environ.get("POSTGRES_PORT", "5432")),
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        dbname=os.environ["POSTGRES_DB"],
        connect_timeout=5,  # seconds; fail fast when the Docker database is not running
    )
    # Lets numpy arrays go into vector columns. They come back as pgvector Vector objects: use as_array() below.
    # Fails if the extension is missing, so a fresh database gets it first.
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    conn.commit()
    register_vector(conn)
    return conn


def as_array(vector) -> np.ndarray:
    """A vector read from the database (a pgvector Vector) or given in Python, as a float32 numpy array."""
    if hasattr(vector, "to_numpy"):
        vector = vector.to_numpy()
    return np.asarray(vector, dtype=np.float32)


if __name__ == "__main__":
    with connect() as conn:
        postgres = conn.execute("SHOW server_version").fetchone()[0]
        pgvector = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()[0]
        print(f"Connected. Postgres {postgres}, pgvector {pgvector}.")
