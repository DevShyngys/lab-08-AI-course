"""Saving and loading: round trip, and every kind of bad file gives a CheckpointError."""

import json

import pytest

from shoplearn import checkpoint
from shoplearn.checkpoint import CheckpointError
from shoplearn.training import Settings, Trainer


@pytest.fixture
def saved(tmp_path):
    trainer = Trainer.start(Settings(fee=200, seed=4))
    trainer.train(777)
    path = tmp_path / "ck.json"
    checkpoint.save(trainer, path)
    return trainer, path


def test_round_trip_then_continue_is_bit_identical(saved, tmp_path):
    trainer, path = saved
    loaded = checkpoint.load(path)
    assert loaded.q.tobytes() == trainer.q.tobytes()
    assert loaded.settings == trainer.settings and loaded.days_trained == 777
    trainer.train(500)
    loaded.train(500)
    assert loaded.q.tobytes() == trainer.q.tobytes()


def test_save_leaves_no_temporary_files(saved, tmp_path):
    _, path = saved
    assert [p.name for p in tmp_path.iterdir()] == [path.name]


def test_missing_file(tmp_path):
    with pytest.raises(CheckpointError, match="not found"):
        checkpoint.load(tmp_path / "nope.json")


@pytest.mark.parametrize("keep", [0, 1, 10, 0.5, 0.99])
def test_truncated_file(saved, keep):
    _, path = saved
    data = path.read_bytes()
    cut = int(len(data) * keep) if isinstance(keep, float) else keep
    path.write_bytes(data[:cut])
    with pytest.raises(CheckpointError, match="damaged|not a shoplearn"):
        checkpoint.load(path)


def test_edited_value_is_detected(saved):
    _, path = saved
    doc = json.loads(path.read_text())
    doc["payload"]["days_trained"] += 1
    path.write_text(json.dumps(doc))
    with pytest.raises(CheckpointError, match="checksum"):
        checkpoint.load(path)


def test_unknown_version(saved):
    _, path = saved
    doc = json.loads(path.read_text())
    doc["version"] = 99
    path.write_text(json.dumps(doc))
    with pytest.raises(CheckpointError, match="version"):
        checkpoint.load(path)


def test_other_json_file(tmp_path):
    path = tmp_path / "other.json"
    path.write_text('{"hello": 1}')
    with pytest.raises(CheckpointError, match="not a shoplearn"):
        checkpoint.load(path)


def test_binary_garbage(tmp_path):
    path = tmp_path / "garbage.json"
    path.write_bytes(b"\xff\xfe\x00garbage")
    with pytest.raises(CheckpointError):
        checkpoint.load(path)


def test_valid_checksum_but_bad_content(saved):
    _, path = saved
    doc = json.loads(path.read_text())
    doc["payload"]["state"] = 42
    doc["sha256"] = checkpoint._digest(doc["payload"])
    path.write_text(json.dumps(doc))
    with pytest.raises(CheckpointError, match="damaged"):
        checkpoint.load(path)
