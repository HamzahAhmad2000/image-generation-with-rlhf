import importlib
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="session", autouse=True)
def test_environment(tmp_path_factory):
    data_dir = tmp_path_factory.mktemp("data")
    os.environ["DATA_DIR"] = str(data_dir)
    os.environ["CKPT_DIR"] = str(data_dir / "ckpts")
    os.environ["IMAGES_DIR"] = str(data_dir / "images")
    os.environ["REWARD_CKPT_PATH"] = str(data_dir / "ckpts" / "reward.pt")
    os.environ["LORA_DIR"] = str(data_dir / "ckpts" / "lora")
    os.environ["DATABASE_URL"] = f"sqlite:///{data_dir}/test.db"
    os.environ["CELERY_BROKER_URL"] = "memory://"
    os.environ["CELERY_BACKEND_URL"] = "memory://"
    os.environ["ENABLE_REWARD_RERANK"] = "false"

    import core.config as core_config
    core_config.load_config.cache_clear()  # type: ignore[attr-defined]

    import core.db as core_db
    importlib.reload(core_db)

    yield Path(data_dir)


@pytest.fixture()
def fastapi_client(test_environment):
    import api.models as models
    import api.db as api_db
    import api.tasks as api_tasks
    import api.main as api_main

    importlib.reload(models)
    importlib.reload(api_db)
    api_db.init_db()
    importlib.reload(api_tasks)
    importlib.reload(api_main)

    app = api_main.create_app()
    client = TestClient(app)
    yield client
