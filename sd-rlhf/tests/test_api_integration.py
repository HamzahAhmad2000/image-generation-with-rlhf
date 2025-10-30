from types import SimpleNamespace

from PIL import Image

import api.main as api_main
from api.models import Image, Preference, Prompt
from core.db import session_scope


def test_generate_and_feedback(fastapi_client, monkeypatch, test_environment):
    images_dir = test_environment / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    metadata = []
    for idx in range(4):
        path = images_dir / f"sample_{idx}.png"
        Image.new("RGB", (16, 16), color=(idx * 20, idx * 20, idx * 20)).save(path)
        metadata.append(
            {
                "variant_index": idx,
                "file_path": str(path),
                "seed": idx + 10,
                "cfg_scale": 5.0,
                "steps": 30,
                "scheduler": "ddim",
            }
        )

    dummy_result = SimpleNamespace(get=lambda timeout: metadata)

    monkeypatch.setattr(api_main, "enqueue_generation", lambda payload: dummy_result)

    response = fastapi_client.post("/generate", json={"prompt": "A sunny beach", "num_images": 4})
    assert response.status_code == 200
    payload = response.json()
    assert payload["prompt_id"] > 0
    assert len(payload["images"]) == 4

    winner_id = payload["images"][0]["image_id"]
    loser_ids = [item["image_id"] for item in payload["images"][1:]]

    fb_resp = fastapi_client.post(
        "/feedback",
        json={
            "prompt_id": payload["prompt_id"],
            "winner_image_id": winner_id,
            "loser_image_ids": loser_ids,
        },
    )
    assert fb_resp.status_code == 200
    assert fb_resp.json()["preferences_added"] == 3

    with session_scope() as session:
        prompt_count = session.query(Prompt).count()
        image_count = session.query(Image).count()
        pref_count = session.query(Preference).count()

    assert prompt_count == 1
    assert image_count == 4
    assert pref_count == 3
