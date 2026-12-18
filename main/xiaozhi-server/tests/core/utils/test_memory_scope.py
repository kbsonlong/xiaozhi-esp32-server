"""speaker 级记忆隔离测试：scope 生成、双层查询合并、对话按说话人分组。"""

import asyncio
import sys
import threading
from pathlib import Path

from core.connection import ConnectionHandler
from core.utils.dialogue import Message
from core.utils.voiceprint_provider import UNKNOWN_SPEAKER_NAME

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))


class _FakeSpeaker:
    def __init__(self, name):
        self.name = name


class _FakeLogger:
    def bind(self, **_kwargs):
        return self

    def info(self, *_a, **_k):
        pass

    def error(self, *_a, **_k):
        pass


class _FakeMemory:
    """记录查询 scope，返回固定文本以验证合并格式。"""

    def __init__(self):
        self.queries = []

    async def query_memory(self, query, role_id=None):
        self.queries.append(role_id)
        if role_id is None:
            return "设备共享记忆"
        return f"{role_id} 的个人记忆"


class _FakeMemoryRecorder:
    """记录保存调用：scope、speaker、消息内容。"""

    def __init__(self):
        self.saved = []

    async def save_memory(self, msgs, session_id=None, role_id=None,
                          speaker=None):
        self.saved.append({
            "role_id": role_id,
            "speaker": speaker,
            "contents": [m.content for m in msgs],
        })


class _RunningLoop:
    """后台线程驱动的事件循环，模拟生产中服务端 loop 的线程归属。

    run_coroutine_threadsafe 要求目标 loop 正在被别的线程运行，
    否则 future.result() 会永久阻塞。
    """

    def __init__(self):
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self.loop.run_forever, daemon=True
        )
        self._thread.start()

    def stop(self):
        self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(timeout=2)
        self.loop.close()


_LOOPS = []


def _conn():
    conn = ConnectionHandler.__new__(ConnectionHandler)
    conn.logger = _FakeLogger()
    conn.device_id = "aa:bb:cc:dd:ee:ff"  # 含冒号的 MAC，验证 scope 不做分割解析
    conn.memory = _FakeMemory()
    holder = _RunningLoop()
    _LOOPS.append(holder)
    conn.loop = holder.loop
    return conn


# ---------- _personal_memory_scope ----------

def test_personal_scope_for_known_speaker():
    conn = _conn()
    scope = conn._personal_memory_scope(_FakeSpeaker("张三"))
    assert scope == "aa:bb:cc:dd:ee:ff:张三"


def test_personal_scope_none_for_unknown_speaker():
    conn = _conn()
    assert conn._personal_memory_scope(_FakeSpeaker(UNKNOWN_SPEAKER_NAME)) is None
    assert conn._personal_memory_scope(_FakeSpeaker("")) is None
    assert conn._personal_memory_scope(None) is None


# ---------- _query_turn_memory ----------

def test_query_merges_personal_and_shared_for_known_speaker():
    conn = _conn()
    result = conn._query_turn_memory("我爱吃辣", _FakeSpeaker("张三"))
    # 双层都查过：个人 scope + 设备级
    assert conn.memory.queries == ["aa:bb:cc:dd:ee:ff:张三", None]
    assert '<speaker_memory speaker="张三">' in result
    assert "张三 的个人记忆" in result
    assert "<shared_memory>" in result
    assert "设备共享记忆" in result


def test_query_device_only_for_unknown_speaker():
    conn = _conn()
    result = conn._query_turn_memory("你好", _FakeSpeaker(UNKNOWN_SPEAKER_NAME))
    assert conn.memory.queries == [None]
    assert "设备共享记忆" in result
    assert "speaker_memory" not in result


def test_query_returns_none_without_memory():
    conn = _conn()
    conn.memory = None
    assert conn._query_turn_memory("hi", _FakeSpeaker("张三")) is None


# ---------- _split_dialogue_by_speaker ----------

def _dialogue_conn(messages):
    conn = _conn()
    conn.memory = _FakeMemoryRecorder()
    conn.dialogue = type("D", (), {"dialogue": messages})
    return conn


def test_split_groups_by_speaker_exclusively():
    msgs = [
        Message(role="user", content="你好", speaker="张三"),
        Message(role="assistant", content="你好呀"),
        Message(role="user", content="天气如何", speaker="李四"),
        Message(role="assistant", content="晴天"),
        Message(role="user", content="嗯嗯", speaker="张三"),
        Message(role="assistant", content="好的"),
    ]
    conn = _dialogue_conn(msgs)
    groups, shared = conn._split_dialogue_by_speaker()
    # 两个说话人各自成组，互不混存
    assert [(name, len(g)) for name, g in groups] == [("张三", 4), ("李四", 2)]
    assert groups[0][1][0].content == "你好"
    assert groups[1][1][0].content == "天气如何"
    assert shared == []


def test_split_unowned_messages_go_shared():
    msgs = [
        Message(role="user", content="谁在说话"),  # 无 speaker 标记
        Message(role="assistant", content="你好"),
    ]
    conn = _dialogue_conn(msgs)
    groups, shared = conn._split_dialogue_by_speaker()
    assert groups == []
    assert [m.content for m in shared] == ["谁在说话", "你好"]


def test_split_unknown_speaker_is_shared_not_personal():
    msgs = [
        Message(role="user", content="在吗", speaker=UNKNOWN_SPEAKER_NAME),
        Message(role="assistant", content="在"),
    ]
    conn = _dialogue_conn(msgs)
    groups, shared = conn._split_dialogue_by_speaker()
    assert groups == []
    assert len(shared) == 2


def test_split_synthetic_prompt_joins_current_speaker():
    """递归续轮的合成 user 提示（无 speaker）并入当前说话人组"""
    msgs = [
        Message(role="user", content="查一下", speaker="张三"),
        Message(role="assistant", content="", tool_calls=[{"id": "t1"}]),
        Message(role="tool", content='{"r": 1}', tool_call_id="t1"),
        Message(role="user", content="[系统提示] 请直接给出最终答案"),
        Message(role="assistant", content="结果是1"),
    ]
    conn = _dialogue_conn(msgs)
    groups, shared = conn._split_dialogue_by_speaker()
    assert [name for name, _ in groups] == ["张三"]
    group = groups[0][1]
    # 合成提示并入张三组；tool 消息不参与分组
    assert "[系统提示]" in group[-2].content
    assert all(m.role != "tool" for m in group)
    assert shared == []


def test_split_system_and_tool_excluded():
    msgs = [
        Message(role="system", content="sys"),
        Message(role="user", content="问题", speaker="张三"),
        Message(role="tool", content="{}", tool_call_id="t"),
    ]
    conn = _dialogue_conn(msgs)
    groups, shared = conn._split_dialogue_by_speaker()
    assert [(name, len(g)) for name, g in groups] == [("张三", 1)]
    assert shared == []


# ---------- mem_local_short scope 存取 ----------

def test_mem_local_short_scope_roundtrip(tmp_path, monkeypatch):
    from core.providers.memory.mem_local_short.mem_local_short import (
        MemoryProvider,
    )

    monkeypatch.setattr(
        "core.providers.memory.mem_local_short.mem_local_short.get_project_dir",
        lambda: str(tmp_path) + "/",
    )
    p = MemoryProvider.__new__(MemoryProvider)
    p.config = {}
    p.role_id = "dev1"
    p.llm = None
    p.short_memory = ""
    p.save_to_file = True
    p.memory_path = str(tmp_path / ".memory.yaml")
    p.scope_memories = {}
    p.load_memory(None)

    class _Llm:
        model_name = "fake"

        def response_no_stream(self, *a, **k):
            return "```json\n{\"k\": \"v\"}\n```"

    p.llm = _Llm()

    # len(msgs) >= 2 才触发保存（user 轮 + assistant 回复）
    msgs = [
        Message(role="user", content="我喜欢辣", speaker="张三"),
        Message(role="assistant", content="好的，记下了"),
    ]
    asyncio.run(p.save_memory(msgs, role_id="dev1:张三", speaker="张三"))
    # 同 scope 再查：读到的是个人 scope 的摘要（mock LLM 的固定 JSON 输出），
    # 且与设备级摘要隔离
    got = asyncio.run(p.query_memory("辣", role_id="dev1:张三"))
    assert '"k"' in got
    assert p.short_memory == ""
    # 个人 scope 叠加的是本 scope 此前的摘要，而非设备级
    asyncio.run(p.save_memory(msgs, role_id="dev1:张三", speaker="张三"))
    assert p.scope_memories["dev1:张三"] == got
    # 跨进程场景：新实例从 YAML 读回
    p2 = MemoryProvider.__new__(MemoryProvider)
    p2.config = {}
    p2.role_id = "dev1"
    p2.short_memory = ""
    p2.save_to_file = True
    p2.memory_path = str(tmp_path / ".memory.yaml")
    p2.scope_memories = {}
    got2 = asyncio.run(p2.query_memory("辣", role_id="dev1:张三"))
    assert got2 == got
