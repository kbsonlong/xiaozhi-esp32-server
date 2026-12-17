import asyncio
import hashlib
import os
import traceback
from pathlib import Path
from typing import TYPE_CHECKING

from config.logger import setup_logging
from core.providers.tts.dto.dto import TTSMessageDTO, SentenceType, ContentType
from plugins_func.register import (
    register_function,
    ToolType,
    ActionResponse,
    Action,
)

if TYPE_CHECKING:
    from core.connection import ConnectionHandler

TAG = __name__
logger = setup_logging()

# 单飞行下载锁：同一时刻只允许一个在线音乐下载，避免磁盘/带宽挤兑
_download_lock = asyncio.Lock()

SEARCH_RESULTS = 6          # bilibili 搜索取前 N 条候选（flat 模式常缺时长，多备几个）
MAX_DURATION_S = 600        # 超过 10 分钟的条目跳过（多为合集/录播）
DOWNLOAD_TIMEOUT_S = 180    # 单曲下载硬超时

# B 站 WBI 风控：无浏览器 UA/Referer 的请求会返回 HTTP 412
BILI_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Referer": "https://www.bilibili.com/",
}


search_play_music_function_desc = {
    "type": "function",
    "function": {
        "name": "search_play_music",
        "description": "当用户想听音乐/歌曲/电台时调用（播放音乐的唯一入口，无论本地有没有）。从B站搜索该歌曲并下载音频后在设备上播放。",
        "parameters": {
            "type": "object",
            "properties": {
                "song_name": {
                    "type": "string",
                    "description": "要搜索的歌曲名（可含歌手名），示例：```用户:播放周杰伦的晴天\n参数：周杰伦 晴天```",
                }
            },
            "required": ["song_name"],
        },
    },
}


def _cache_dir() -> Path:
    """持久缓存目录。不能用 tmp/ —— TTS 播完 FILE 会删除 output_dir 下的文件。"""
    d = Path("data/music_cache")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _prune_cache(max_files: int = 100):
    """超上限删最老的缓存文件，防止磁盘无限增长。"""
    files = sorted(
        _cache_dir().glob("*.mp3"), key=lambda p: p.stat().st_mtime
    )
    for p in files[:-max_files] if len(files) > max_files else []:
        try:
            p.unlink()
        except OSError:
            pass


def _search_bilibili(query: str):
    """搜索并返回第一个时长合适的候选 {url,title,duration}。"""
    import yt_dlp

    ydl_opts = {"quiet": True, "no_warnings": True, "extract_flat": True, "http_headers": BILI_HEADERS}
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(f"bilisearch{SEARCH_RESULTS}:{query}", download=False)
    entries = [e for e in (info or {}).get("entries") or [] if e]
    # 优先选已知时长且 <= 上限的条目；flat 模式时长常为 0（未知），仅作 fallback
    known = [e for e in entries if e.get("duration") and e["duration"] <= MAX_DURATION_S]
    pool = known or entries
    for entry in pool:
        url = entry.get("url") or entry.get("webpage_url")
        if url:
            return {
                "url": url,
                "title": entry.get("title") or query,
                "duration": entry.get("duration") or 0,
            }
    return None


def _download_audio(url: str, song_key: str) -> str:
    """下载最佳音轨并转 mp3（16k 单声道，减小体积），返回本地文件路径。"""
    import yt_dlp
    from yt_dlp.postprocessor.ffmpeg import FFmpegExtractAudioPP  # noqa: F401 确认可用

    out_base = str(_cache_dir() / song_key)
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "format": "bestaudio/best",
        "outtmpl": out_base + ".%(ext)s",
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "64",
            }
        ],
        "noplaylist": True,
        "socket_timeout": 30,
        "http_headers": BILI_HEADERS,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])
    return out_base + ".mp3"


@register_function(
    "search_play_music", search_play_music_function_desc, ToolType.SYSTEM_CTL
)
async def search_play_music(conn: "ConnectionHandler", song_name: str):
    query = (song_name or "").strip()
    if not query:
        return ActionResponse(
            action=Action.RESPONSE, result="歌名为空", response="你想听什么歌呢？"
        )
    try:
        picked = await asyncio.to_thread(_search_bilibili, query)
        if not picked:
            return ActionResponse(
                action=Action.RESPONSE,
                result="搜索无结果",
                response=f"没有找到《{query}》相关的音频",
            )

        text = f"正在为您在线搜索并播放，《{picked['title']}》"
        conn.tts.store_tts_text(conn.sentence_id, text)
        if getattr(conn, "intent_type", None) == "intent_llm":
            conn.tts.tts_text_queue.put(
                TTSMessageDTO(
                    sentence_id=conn.sentence_id,
                    sentence_type=SentenceType.FIRST,
                    content_type=ContentType.ACTION,
                )
            )
        conn.tts.tts_text_queue.put(
            TTSMessageDTO(
                sentence_id=conn.sentence_id,
                sentence_type=SentenceType.MIDDLE,
                content_type=ContentType.TEXT,
                content_detail=text,
            )
        )

        song_key = hashlib.md5(picked["url"].encode()).hexdigest()[:16]
        mp3_path = _cache_dir() / (song_key + ".mp3")
        if not mp3_path.exists():
            async with _download_lock:
                if not mp3_path.exists():  # double-check 持锁后复查
                    mp3_path = await asyncio.wait_for(
                        asyncio.to_thread(_download_audio, picked["url"], song_key),
                        timeout=DOWNLOAD_TIMEOUT_S,
                    )
            await asyncio.to_thread(_prune_cache)

        conn.tts.tts_text_queue.put(
            TTSMessageDTO(
                sentence_id=conn.sentence_id,
                sentence_type=SentenceType.MIDDLE,
                content_type=ContentType.FILE,
                content_file=str(mp3_path),
            )
        )
        if getattr(conn, "intent_type", None) == "intent_llm":
            conn.tts.tts_text_queue.put(
                TTSMessageDTO(
                    sentence_id=conn.sentence_id,
                    sentence_type=SentenceType.LAST,
                    content_type=ContentType.ACTION,
                )
            )

        logger.bind(tag=TAG).info(f"在线播放: {picked['title']} <- {picked['url']}")
        return ActionResponse(
            action=Action.RECORD,
            result=f"已开始播放 {picked['title']}",
            response=f"正在播放《{picked['title']}》",
        )
    except asyncio.TimeoutError:
        logger.bind(tag=TAG).error(f"在线音乐下载超时: {query}")
        return ActionResponse(
            action=Action.RESPONSE, result="下载超时", response="这首歌曲下载太慢了，换一首试试吧"
        )
    except Exception as e:
        logger.bind(tag=TAG).error(f"在线播放失败: {str(e)}\n{traceback.format_exc()}")
        return ActionResponse(
            action=Action.RESPONSE, result=str(e), response="在线播放出错了，请稍后再试"
        )
