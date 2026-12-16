import os
import uuid
import asyncio
import tempfile
from datetime import datetime

from config.logger import setup_logging
from core.providers.tts.base import TTSProviderBase

TAG = __name__

logger = setup_logging()


class TTSProvider(TTSProviderBase):
    """macOS 本地语音合成：基于系统自带 /usr/bin/say（纯离线、零成本）。

    输出固定为 24000Hz Int16 单声道 WAV，与 xiaozhi 全链路音频格式一致，
    无需重采样。参考 eccstartup/desktop-ai（知了）的本地 TTS 兜底方案。
    """

    def __init__(self, config, delete_audio_file):
        super().__init__(config, delete_audio_file)
        self.say_bin = config.get("say_path", "/usr/bin/say")
        self.voice = config.get("voice", "Tingting")
        # 语速（words per minute），0/留空 = 系统默认
        self.rate = str(config.get("rate", "0")).strip()
        # 音频数据格式：24000Hz Int16 单声道（xiaozhi 链路原生格式）
        self.data_format = config.get("data_format", "LEI16@24000")
        self.audio_file_type = "wav"

    def generate_filename(self, extension=".wav"):
        return os.path.join(
            self.output_file,
            f"tts-{datetime.now().date()}@{uuid.uuid4().hex}{extension}",
        )

    def _build_cmd(self, output_file=None):
        cmd = [self.say_bin, "-v", self.voice]
        if self.rate and self.rate != "0":
            cmd += ["-r", self.rate]
        if output_file:
            cmd += [f"--data-format={self.data_format}", "-o", output_file]
        return cmd

    async def text_to_speak(self, text, output_file):
        text = (text or "").strip()
        if not text:
            return b""

        # delete_audio_file 模式：无落地文件参数时先写临时文件再读回字节
        tmp_file = None
        if not output_file:
            fd, tmp_file = tempfile.mkstemp(suffix=".wav", prefix="say-tts-")
            os.close(fd)
            output_file = tmp_file

        try:
            os.makedirs(os.path.dirname(output_file), exist_ok=True)
            proc = await asyncio.create_subprocess_exec(
                *self._build_cmd(output_file),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
            # 文本走 stdin，避免超长文本触发 argv 上限（与知了同款做法）
            _, stderr = await proc.communicate(text.encode("utf-8"))

            if proc.returncode != 0 or not os.path.exists(output_file):
                err = (stderr or b"").decode("utf-8", errors="replace").strip()
                raise Exception(f"macOS say TTS 失败 (exit {proc.returncode}): {err}")

            if tmp_file:
                with open(tmp_file, "rb") as f:
                    return f.read()
            return None
        finally:
            if tmp_file:
                try:
                    os.unlink(tmp_file)
                except OSError:
                    pass
