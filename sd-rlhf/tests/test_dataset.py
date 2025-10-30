import json
from pathlib import Path

from PIL import Image

from api.models import Image as ImageModel, Preference, Prompt
from core.db import session_scope
from training.dataset import PreferenceTripletDataset


def test_dataset_from_json(tmp_path):
    payload = [{"prompt_text": "hello", "winner_path": "a.png", "loser_path": "b.png"}]
    path = tmp_path / "prefs.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    dataset = PreferenceTripletDataset.from_json(path)
    assert len(dataset) == 1
    assert dataset[0].prompt_text == "hello"


def test_dataset_from_database(tmp_path):
    winner = tmp_path / "winner.png"
    loser = tmp_path / "loser.png"
    for target, color in [(winner, (255, 0, 0)), (loser, (0, 0, 255))]:
        img = Image.new("RGB", (16, 16), color=color)
        img.save(target)

    with session_scope() as session:
        prompt = Prompt(text="A test prompt")
        session.add(prompt)
        session.flush()

        win_image = ImageModel(
            prompt_id=prompt.id,
            variant_index=0,
            file_path=str(winner),
            seed=1,
            cfg_scale=5.0,
            steps=30,
            scheduler="ddim",
        )
        lose_image = ImageModel(
            prompt_id=prompt.id,
            variant_index=1,
            file_path=str(loser),
            seed=2,
            cfg_scale=5.0,
            steps=30,
            scheduler="ddim",
        )
        session.add_all([win_image, lose_image])
        session.flush()

        preference = Preference(
            prompt_id=prompt.id,
            winner_image_id=win_image.id,
            loser_image_id=lose_image.id,
        )
        session.add(preference)

    dataset = PreferenceTripletDataset.from_database()
    assert len(dataset) == 1
    row = dataset[0]
    assert Path(row.winner_path) == winner
    assert Path(row.loser_path) == loser
