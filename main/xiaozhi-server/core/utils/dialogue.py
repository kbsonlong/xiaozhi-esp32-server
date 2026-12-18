import uuid
import re
from typing import List, Dict
from datetime import datetime

from core.utils.voiceprint_provider import UNKNOWN_SPEAKER_NAME


class Message:
    def __init__(
            self,
            role: str,
            content: str = None,
            uniq_id: str = None,
            tool_calls=None,
            tool_call_id=None,
            is_temporary=False,
            speaker=None,
    ):
        self.uniq_id = uniq_id if uniq_id is not None else str(uuid.uuid4())
        self.role = role
        self.content = content
        self.tool_calls = tool_calls
        self.tool_call_id = tool_call_id
        self.is_temporary = is_temporary  # 标记临时消息（如工具调用提醒）
        # 本轮声纹说话人标记（仅顶层 user 消息），供记忆保存按说话人分组使用
        self.speaker = speaker


class Dialogue:
    def __init__(self):
        self.dialogue: List[Message] = []

    def put(self, message: Message):
        self.dialogue.append(message)

    def getMessages(self, m, dialogue):
        if m.tool_calls is not None:
            dialogue.append({"role": m.role, "tool_calls": m.tool_calls})
        elif m.role == "tool":
            dialogue.append(
                {
                    "role": m.role,
                    "tool_call_id": (
                        str(uuid.uuid4()) if m.tool_call_id is None else m.tool_call_id
                    ),
                    "content": m.content,
                }
            )
        else:
            dialogue.append({"role": m.role, "content": m.content})

    def get_llm_dialogue(self) -> List[Dict[str, str]]:
        # 直接调用get_llm_dialogue_with_memory，传入None作为memory_str
        # 这样确保说话人功能在所有调用路径下都生效
        return self.get_llm_dialogue_with_memory(None, None)

    def update_system_message(self, new_content: str):
        """更新或添加系统消息（设置时定格，逐轮不再变动）。

        稳定前缀的前提：system 内容在设置时刻冻结——时间占位符定格为
        设置时刻（时间类实时问题由意图层实时路径回答），空 <memory>
        占位块直接移除，避免构建期逐轮改写 system 导致前缀缓存失效。
        """
        # 查找第一个系统消息
        system_msg = next((msg for msg in self.dialogue if msg.role == "system"), None)
        content = new_content.replace(
            "{{current_time}}", datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )
        content = re.sub(r"<memory>\s*</memory>\n?", "", content)
        content = re.sub(r"\n{3,}", "\n\n", content).strip()
        if system_msg:
            system_msg.content = content
        else:
            self.put(Message(role="system", content=content))

    def _ensure_tool_calls_complete(self, messages: List[Message]) -> List[Message]:
        """
        确保所有 tool_calls 都有对应的 tool 响应
        修复被打断导致的悬空 tool_calls，防止大模型 API 报 400 错误
        """
        pending_tool_calls = set()
        result = []

        for msg in messages:
            result.append(msg)

            if msg.role == "assistant" and msg.tool_calls:
                for tc in msg.tool_calls:
                    tc_id = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)
                    if tc_id:
                        pending_tool_calls.add(tc_id)

            elif msg.role == "tool" and msg.tool_call_id:
                pending_tool_calls.discard(msg.tool_call_id)

        for missing_id in pending_tool_calls:
            dummy_tool_msg = Message(
                role="tool",
                content='{"status": "interrupted", "message": "动作已取消/被打断"}',
                tool_call_id=missing_id
            )
            result.append(dummy_tool_msg)

        return result

    def get_llm_dialogue_with_memory(
            self, memory_str: str = None, voiceprint_config: dict = None,
            current_speaker: str = None,
    ) -> List[Dict[str, str]]:
        """构建 LLM 上下文（稳定前缀 + 动态尾部）。

        system 与历史消息原样输出（前缀字节级稳定，命中 LLM 前缀缓存）；
        逐轮变动的记忆与说话人身份并入末尾 user 消息（位于缓存范围外），
        不再回写 system。工具结果重入轮（末尾非 user）不注入，与旧逻辑
        "仅在有用户输入时查询记忆"的行为一致。
        """
        dialogue = []

        # 添加系统提示：内容在 update_system_message 设置时已定格（含时间），
        # 此处原样使用，保证逐轮字节级一致
        system_message = next(
            (msg for msg in self.dialogue if msg.role == "system"), None
        )

        if system_message:
            dialogue.append({"role": "system", "content": system_message.content})

        # 第二段：few-shot 示例（会话内不变）
        non_system_messages = [m for m in self.dialogue if m.role != "system"]
        fewshot_messages = [m for m in non_system_messages if m.is_temporary]
        complete_fewshot = self._ensure_tool_calls_complete(fewshot_messages)
        for m in complete_fewshot:
            self.getMessages(m, dialogue)

        # 第三段：实际对话历史（不含 few-shot）
        actual_messages = [m for m in non_system_messages if not m.is_temporary]
        complete_actual = self._ensure_tool_calls_complete(actual_messages)
        for m in complete_actual:
            self.getMessages(m, dialogue)

        # 尾部动态注入：本轮记忆 + 首次说话人身份（仅当末尾是本轮 user 消息）
        self._append_turn_context(
            dialogue, memory_str, voiceprint_config, current_speaker
        )

        return dialogue

    def _append_turn_context(
            self, dialogue: List[Dict[str, str]], memory_str: str,
            voiceprint_config: dict, current_speaker: str,
    ):
        """把逐轮变动内容并入末尾 user 消息，保持前缀稳定。

        注入只影响本次请求的构建结果，不回写历史存储：上一轮消息进入
        历史后保持原样，逐轮变动的记忆只出现在本轮末尾，前缀缓存可
        覆盖 system、few-shot 与全部既有历史。
        """
        if not dialogue or dialogue[-1].get("role") != "user":
            return
        sections = []
        if memory_str:
            sections.append(f"<memory>\n{memory_str}\n</memory>")
        speakers_info = self._build_speakers_info(voiceprint_config, current_speaker)
        if speakers_info:
            sections.append(speakers_info)
        if not sections:
            return
        last = dialogue[-1]
        base = last.get("content") or ""
        last["content"] = (base + "\n" if base else "") + "\n".join(sections)

    @staticmethod
    def _build_speakers_info(voiceprint_config: dict, current_speaker: str) -> str:
        """构建说话人身份注入块。仅在传入有效身份时输出（首次注入由
        调用方门控），避免列表里的名字每轮重复诱导模型反复称呼。"""
        try:
            name = (current_speaker or "").strip()
            if not name or name == UNKNOWN_SPEAKER_NAME:
                return ""
            speakers = (voiceprint_config or {}).get("speakers", [])
            info = "\n<speakers_info>"
            info += f"\n当前说话人：{name}"
            for speaker_str in speakers:
                try:
                    parts = speaker_str.split(",", 2)
                    if len(parts) >= 2:
                        speaker_name = parts[1].strip()
                        description = parts[2].strip() if len(parts) >= 3 else ""
                        info += f"\n- {speaker_name}：{description}"
                except Exception:
                    pass
            info += "\n</speakers_info>"
            return info
        except Exception:
            return ""
