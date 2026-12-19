"""设备语音本地持久化 (评测数据集采集)。

在 ASR handle_voice_stop 处把每段完整话语落盘: wav + index.jsonl 元数据。
默认关闭; 开启方式二选一:
  1. 配置块 (data/.config.yaml 与模板 config.yaml 同步加):
       dataset_recorder:
         enable: true
         save_dir: data/dataset
  2. 环境变量: XIAOZHI_DATASET_DIR=<目录>

设计约束: 落盘在后台线程执行, 任何异常只打日志, 不影响对话主链路。
产物格式与 Astra eval 数据集对齐 (16k/mono/16bit wav + jsonl manifest)。
"""

from __future__ import annotations

import json
import os
import threading
import time
import wave
from pathlib import Path
from typing import Any

from config.logger import setup_logging

TAG = __name__
logger = setup_logging()

SAMPLE_RATE = 16000
SAMPLE_WIDTH = 2
CHANNELS = 1


def resolve_config(conn: Any) -> dict[str, Any] | None:
    """返回 {enable, save_dir}; 未启用返回 None。env 优先级高于配置块。"""
    env_dir = os.getenv("XIAOZHI_DATASET_DIR")
    if env_dir:
        return {"enable": True, "save_dir": env_dir}
    block = conn.config.get("dataset_recorder") if isinstance(conn.config, dict) else None
    if isinstance(block, dict) and block.get("enable"):
        return {"enable": True, "save_dir": block.get("save_dir", "data/dataset")}
    return None


def record_utterance(
    conn: Any, pcm_bytes: bytes, raw_text: Any, speaker_name: str = ""
) -> str | None:
    """落盘一段话语, 返回 wav 路径; 未启用/失败返回 None。"""
    cfg = resolve_config(conn)
    if not cfg or not pcm_bytes:
        return None
    try:
        save_dir = Path(cfg["save_dir"])
        utter_dir = save_dir / "utterances"
        utter_dir.mkdir(parents=True, exist_ok=True)

        device_id = str(conn.headers.get("device-id", "unknown"))[:23]
        ts = time.strftime("%Y%m%d-%H%M%S")
        stem = f"{ts}_{device_id}"
        wav_path = utter_dir / f"{stem}.wav"
        _write_wav(wav_path, pcm_bytes)

        entry: dict[str, Any] = {
            "id": stem,
            "wav": str(wav_path),
            "device_id": device_id,
            "timestamp": time.time(),
            "duration_s": round(len(pcm_bytes) / (SAMPLE_RATE * SAMPLE_WIDTH), 3),
            "speaker": speaker_name,
            "session_id": getattr(conn, "session_id", ""),
        }
        if isinstance(raw_text, dict):
            # FunASR dict: content/language/emotion 拆开存, 不存 JSON 串
            entry["asr_text"] = raw_text.get("content", "")
            entry["language"] = raw_text.get("language", "")
            entry["emotion"] = raw_text.get("emotion", "")
        else:
            entry["asr_text"] = str(raw_text or "")
        _append_index(save_dir / "index.jsonl", entry)
        logger.bind(tag=TAG).info(f"数据集已持久化: {wav_path} ({entry['duration_s']}s)")
        return str(wav_path)
    except Exception as exc:  # 持久化永不影响对话
        logger.bind(tag=TAG).error(f"数据集持久化失败: {exc}")
        return None


def record_utterance_async(
    conn: Any, pcm_bytes: bytes, raw_text: Any, speaker_name: str = ""
) -> None:
    """后台线程落盘, 不阻塞事件循环。"""
    threading.Thread(
        target=record_utterance,
        args=(conn, pcm_bytes, raw_text, speaker_name),
        daemon=True,
        name="dataset-recorder",
    ).start()


def _write_wav(path: Path, pcm_bytes: bytes) -> None:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(CHANNELS)
        handle.setsampwidth(SAMPLE_WIDTH)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(pcm_bytes)


def _append_index(index_path: Path, entry: dict[str, Any]) -> None:
    with index_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
