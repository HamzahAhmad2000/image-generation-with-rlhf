"""Initialise the SD-RLHF database schema from outside the API."""

from api.db import init_db

if __name__ == "__main__":
    init_db()
