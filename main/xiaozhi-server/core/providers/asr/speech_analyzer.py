import os
import time
import asyncio

from config.logger import setup_logging
from core.providers.asr.base import ASRProviderBase
from core.providers.asr.dto.dto import InterfaceType
from typing import Optional, Tuple, List

TAG = __name__
logger = setup_logging()

DEFAULT_BIN = "/Volumes/nfs/tools/cicada-transcribe"
SUBPROCESS_TIMEOUT = 30  # 秒；短对话音频远用不到，超时即判失败


class ASRProvider(ASRProviderBase):
    """macOS SpeechAnalyzer 本机 ASR（cicada-transcribe CLI 封装）。

    实测（2026-12-16，Mac mini M4 / macOS 26）：热启动整段识别 ~0.2s，
    冷启动 ~2.2s，纯离线、无模型下载、自动标点与数字归一化。
    输入为 base 层生成的 16kHz/16bit/mono 临时 WAV（requires_file=True）。
    """

    def __init__(self, config: dict, delete_audio_file: bool):
        super().__init__()

        self.interface_type = InterfaceType.LOCAL
        self.transcribe_bin = config.get("transcribe_bin") or DEFAULT_BIN
        self.language = config.get("language") or "zh-CN"
        self.output_dir = config.get("output_dir", "tmp/")
        self.delete_audio_file = delete_audio_file

        os.makedirs(self.output_dir, exist_ok=True)
        if not os.path.isfile(self.transcribe_bin):
            raise FileNotFoundError(
                f"transcribe 二进制不存在: {self.transcribe_bin}"
                "（编译: swiftc -o cicada-transcribe transcribe.swift）"
            )

    # 走 base 层的临时 WAV 文件通道，自动生成+自动清理
    def requires_file(self) -> bool:
        return True

    def prefers_temp_file(self) -> bool:
        return True

    async def speech_to_text(
        self, opus_data: List[bytes], session_id: str, artifacts=None
    ) -> Tuple[Optional[str], Optional[str]]:
        if artifacts is None or not artifacts.temp_path:
            return "", None

        start_time = time.time()
        text = await self._transcribe(artifacts.temp_path)
        if text is None:
            return "", artifacts.file_path

        logger.bind(tag=TAG).debug(
            f"语音识别耗时: {time.time() - start_time:.3f}s | 结果: {text}"
        )
        return {"content": text}, artifacts.file_path

    async def _transcribe(self, wav_path: str) -> Optional[str]:
        """调用 CLI，解析 'zh-CN => 识别文本' 输出行；失败返回 None。"""
        try:
            proc = await asyncio.create_subprocess_exec(
                self.transcribe_bin,
                wav_path,
                self.language,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), SUBPROCESS_TIMEOUT)
        except asyncio.TimeoutError:
            proc.kill()
            logger.bind(tag=TAG).error(f"语音识别超时（>{SUBPROCESS_TIMEOUT}s）")
            return None
        except Exception as e:
            logger.bind(tag=TAG).error(f"语音识别失败: {e}", exc_info=True)
            return None

        if proc.returncode != 0:
            logger.bind(tag=TAG).error(
                f"transcribe 退出码 {proc.returncode}: {stderr.decode(errors='replace').strip()}"
            )
            return None

        # 输出末行: "<lang> => <text>"
        for line in reversed(stdout.decode(errors="replace").splitlines()):
            if "=>" in line:
                return line.split("=>", 1)[1].strip()
        logger.bind(tag=TAG).warning(f"无法解析 transcribe 输出: {stdout[:200]!r}")
        return None
