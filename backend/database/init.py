import logging

from backend.database.base import Base
from backend.database.session import engine

logger = logging.getLogger("neuroroute.database")


def initialize_database() -> None:
    """Create all registered database tables."""
    # Import models so they are registered with Base.metadata.
    from backend.database import models  # noqa: F401

    try:
        Base.metadata.create_all(bind=engine)
        logger.info("Database tables initialized successfully.")

    except Exception:
        logger.exception("Database initialization failed.")
        raise