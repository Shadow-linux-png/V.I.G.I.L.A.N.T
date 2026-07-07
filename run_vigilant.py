#!/usr/bin/env python3
"""Entry point for the VIGILANT intrusion detection dashboard."""

import uvicorn

from vigilant.config import HOST, PORT, RELOAD
from vigilant.utilities import setup_logging

logger = setup_logging()


def main() -> None:
    logger.info("Starting VIGILANT dashboard on http://%s:%s", HOST, PORT)
    uvicorn.run(
        "vigilant.backend.app:app",
        host=HOST,
        port=PORT,
        reload=RELOAD,
    )


if __name__ == "__main__":
    main()
