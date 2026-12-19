"""dataset_recorder 单元测试: 开关解析 / wav+jsonl 落盘 / FunASR dict / 异常吞噬。"""

from __future__ import annotations

import json
import wave
from types import SimpleNamespace

import pytest

from core.utils import dataset_recorder as dr


def make_conn(config=None, device_id="94:a9:90:1d:5d:9c"):
    return SimpleNamespace(
        config=config if config is not None else {},
        headers={"device-id": device_id},
        session_id="sess-1",
    )


def test_resolve_config_disabled_by_default(tmp_path):
    assert dr.resolve_config(make_conn({})) is None
    assert dr.resolve_config(make_conn({"dataset_recorder": {"enable": False}})) is None


def test_resolve_config_from_block_and_env(tmp_path, monkeypatch):
    conn = make_conn({"dataset_recorder": {"enable": True, "save_dir": str(tmp_path)}})
    cfg = dr.resolve_config(conn)
    assert cfg == {"enable": True, "save_dir": str(tmp_path)}
    # env 优先
    monkeypatch.setenv("XIAOZHI_DATASET_DIR", "/tmp/envdir")
    assert dr.resolve_config(conn)["save_dir"] == "/tmp/envdir"


def test_record_utterance_writes_wav_and_index(tmp_path, monkeypatch):
    monkeypatch.delenv("XIAOZHI_DATASET_DIR", raising=False)
    pcm = b"\x00\x01" * 3200  # 0.2s @16k/16bit
    conn = make_conn({"dataset_recorder": {"enable": True, "save_dir": str(tmp_path)}})
    wav = dr.record_utterance(conn, pcm, "你好世界", speaker_name="kb")
    assert wav is not None
    with wave.open(wav, "rb") as handle:
        assert handle.getframerate() == 16000
        assert handle.getnchannels() == 1
        assert handle.getsampwidth() == 2
        assert handle.getnframes() == 3200
    entries = [json.loads(line) for line in (tmp_path / "index.jsonl").read_text().splitlines()]
    assert len(entries) == 1
    entry = entries[0]
    assert entry["asr_text"] == "你好世界"
    assert entry["speaker"] == "kb"
    assert entry["duration_s"] == 0.2
    assert entry["device_id"] == "94:a9:90:1d:5d:9c"


def test_record_utterance_funasr_dict(tmp_path):
    pcm = b"\x00\x00" * 1600
    conn = make_conn({"dataset_recorder": {"enable": True, "save_dir": str(tmp_path)}})
    raw = {"content": "打开灯", "language": "zh", "emotion": "neutral"}
    dr.record_utterance(conn, pcm, raw)
    entry = json.loads((tmp_path / "index.jsonl").read_text().splitlines()[0])
    assert entry["asr_text"] == "打开灯"
    assert entry["language"] == "zh"
    assert entry["emotion"] == "neutral"


def test_record_utterance_swallows_errors(tmp_path, monkeypatch):
    # save_dir 指向一个文件 → 写盘必失败, 但不得抛异常
    blocker = tmp_path / "blocker"
    blocker.write_text("not a dir")
    monkeypatch.setenv("XIAOZHI_DATASET_DIR", str(blocker))
    conn = make_conn()
    assert dr.record_utterance(conn, b"\x00\x00" * 160, "x") is None


def test_record_utterance_empty_pcm_skipped(tmp_path, monkeypatch):
    monkeypatch.setenv("XIAOZHI_DATASET_DIR", str(tmp_path))
    assert dr.record_utterance(make_conn(), b"", "x") is None
