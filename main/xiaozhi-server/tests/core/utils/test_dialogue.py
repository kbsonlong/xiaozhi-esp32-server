"""Tests for the Message/Dialogue classes used to build LLM context."""
import pytest

from core.utils.dialogue import Dialogue, Message


def test_message_assigns_default_uniq_id():
    m = Message(role="user", content="hi")
    assert m.uniq_id is not None
    assert len(m.uniq_id) > 0


def test_message_preserves_explicit_uniq_id():
    m = Message(role="user", content="hi", uniq_id="abc")
    assert m.uniq_id == "abc"


def test_message_default_is_not_temporary():
    m = Message(role="user", content="hi")
    assert m.is_temporary is False


def test_message_tool_call_id_default_is_none():
    m = Message(role="user", content="hi")
    assert m.tool_call_id is None


def test_dialogue_starts_empty():
    d = Dialogue()
    assert d.dialogue == []


def test_dialogue_put_appends_message():
    d = Dialogue()
    d.put(Message(role="user", content="hi"))
    d.put(Message(role="assistant", content="hello"))
    assert len(d.dialogue) == 2


def test_dialogue_get_llm_dialogue_includes_user_and_assistant():
    d = Dialogue()
    d.put(Message(role="user", content="hi"))
    d.put(Message(role="assistant", content="hello"))
    msgs = d.get_llm_dialogue()
    assert {"role": "user", "content": "hi"} in msgs
    assert {"role": "assistant", "content": "hello"} in msgs


def test_dialogue_update_system_message_replaces_existing():
    d = Dialogue()
    d.update_system_message("you are a helper")
    d.update_system_message("you are a coder")
    system_msgs = [m for m in d.dialogue if m.role == "system"]
    assert len(system_msgs) == 1
    assert system_msgs[0].content == "you are a coder"


def test_dialogue_update_system_message_creates_when_missing():
    d = Dialogue()
    d.update_system_message("you are a coder")
    assert len(d.dialogue) == 1
    assert d.dialogue[0].role == "system"


@pytest.mark.asyncio
async def test_memory_injected_into_trailing_user_message():
    """记忆并入末尾 user 消息，system 保持不变（稳定前缀）"""
    d = Dialogue()
    d.update_system_message("You are a helper. <memory></memory>")
    d.put(Message(role="user", content="今天天气怎么样"))
    msgs = d.get_llm_dialogue_with_memory(memory_str="user likes cats")
    system = next(m for m in msgs if m["role"] == "system")
    user = msgs[-1]
    assert system["content"] == "You are a helper."
    assert "<memory>" not in system["content"]
    assert "user likes cats" in user["content"]
    assert "今天天气怎么样" in user["content"]


@pytest.mark.asyncio
async def test_update_system_message_freezes_time_and_removes_empty_memory():
    """system 设置时定格时间占位符并移除空记忆占位块"""
    d = Dialogue()
    d.update_system_message(
        "Time: {{current_time}}\n<memory>\n</memory>\nBe nice."
    )
    system = next(m for m in d.dialogue if m.role == "system")
    assert "{{current_time}}" not in system.content
    assert "<memory>" not in system.content
    assert "Be nice." in system.content


@pytest.mark.asyncio
async def test_prefix_stable_across_turns_with_changing_memory():
    """逐轮记忆变化时，system+历史字节级不变，仅末尾 user 消息不同"""
    d = Dialogue()
    d.update_system_message("Helper. <memory></memory>")
    d.put(Message(role="user", content="问题一"))
    d.put(Message(role="assistant", content="答案一"))
    d.put(Message(role="user", content="问题二"))

    msgs_t1 = d.get_llm_dialogue_with_memory(memory_str="记忆A")
    msgs_t2 = d.get_llm_dialogue_with_memory(memory_str="记忆B")

    # 前缀（system 到倒数第二条）逐轮字节级一致
    assert msgs_t1[:-1] == msgs_t2[:-1]
    # 差异只出现在末尾 user 消息
    assert "记忆A" in msgs_t1[-1]["content"]
    assert "记忆B" in msgs_t2[-1]["content"]
    assert "记忆A" not in msgs_t2[-1]["content"]
    # 历史存储未被回写
    assert d.dialogue[-1].content == "问题二"


@pytest.mark.asyncio
async def test_no_injection_when_last_message_is_not_user():
    """工具结果重入轮（末尾非 user）不注入记忆，与旧查询门控一致"""
    d = Dialogue()
    d.update_system_message("Helper. <memory></memory>")
    d.put(Message(role="user", content="放首歌"))
    d.put(Message(role="tool", content='{"status": "ok"}', tool_call_id="t1"))
    msgs = d.get_llm_dialogue_with_memory(memory_str="some memory")
    assert all("some memory" not in m["content"] for m in msgs)


@pytest.mark.asyncio
async def test_speaker_info_injected_once_into_trailing_user_message():
    """说话人身份并入末尾 user 消息（调用方首次门控），含成员描述"""
    d = Dialogue()
    d.update_system_message("Helper. <memory></memory>")
    d.put(Message(role="user", content="你好"))
    msgs = d.get_llm_dialogue_with_memory(
        memory_str=None,
        voiceprint_config={"speakers": ["0,zhang,张三,爸爸"]},
        current_speaker="zhang",
    )
    system = next(m for m in msgs if m["role"] == "system")
    assert "speakers_info" not in system["content"]
    assert "当前说话人：zhang" in msgs[-1]["content"]
    assert "张三" in msgs[-1]["content"]
    # UNKNOWN 说话人不注入
    d.put(Message(role="user", content="再来一句"))
    msgs2 = d.get_llm_dialogue_with_memory(
        memory_str=None, voiceprint_config={"speakers": []},
        current_speaker="未知说话人",
    )
    assert "speakers_info" not in msgs2[-1]["content"]


def test_message_speaker_field_default_and_explicit():
    m1 = Message(role="user", content="hi")
    assert m1.speaker is None
    m2 = Message(role="user", content="hi", speaker="zhang")
    assert m2.speaker == "zhang"


@pytest.mark.asyncio
async def test_get_llm_dialogue_separates_temporary_few_shot_from_actual_history():
    d = Dialogue()
    d.put(Message(role="user", content="real user msg", is_temporary=False))
    d.put(Message(role="user", content="fewshot example", is_temporary=True))
    msgs = d.get_llm_dialogue()
    contents = [m["content"] for m in msgs if m["role"] == "user"]
    assert "real user msg" in contents
    assert "fewshot example" in contents