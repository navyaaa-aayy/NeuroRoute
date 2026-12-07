from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker, Session

from backend.core.config import settings


def _get_database_url() -> str:
    """Return the configured database URL."""
    database_url = settings.DATABASE_URL

    if not database_url:
        raise ValueError("DATABASE_URL is not configured.")

    return database_url


def create_database_engine() -> Engine:
    """Create the SQLAlchemy database engine."""
    database_url = _get_database_url()

    connect_args = {}

    if database_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False

    return create_engine(
        database_url,
        connect_args=connect_args,
        pool_pre_ping=True,
    )


engine = create_database_engine()

SessionLocal = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
    expire_on_commit=False,
)


def get_db():
    """Provide a database session and always close it."""
    db: Session = SessionLocal()

    try:
        yield db
    finally:
        db.close()