# DeepAgent LLM Provider
# 将 deepagents (LangGraph DeepAgent) 以 provider 方式接入 xiaozhi-server：
# - 协议不变：仍实现 LLMProviderBase 的 response / response_with_functions 接口
# - 不引入新服务：agent 进程内运行，服务端函数（如 search_play_music）通过
#   "工具桥接" 回传给 connection 执行（function_call 原链路不变）
# - 失败降级：agent 链路异常时自动回退到 OpenAI 兼容单轮流式（与普通 LLM 一致）
import json
import uuid
from typing import Any, Optional

from config.logger import setup_logging
from core.providers.llm.base import LLMProviderBase

TAG = __name__
logger = setup_logging()

# 懒加载标记：deepagents/langchain 仅在实例化 DeepAgentLLM 时才 import，
# 未安装依赖的服务器不受影响（create_instance 按需加载模块）
_deepagents_loaded = False


def _load_deepagents():
    """懒加载 deepagents 相关依赖"""
    global _deepagents_loaded
    if _deepagents_loaded:
        return
    try:
        import deepagents  # noqa: F401
        import langchain_openai  # noqa: F401
        import langchain_core  # noqa: F401
        import pydantic  # noqa: F401
        _deepagents_loaded = True
    except ImportError as e:
        raise RuntimeError(
            "DeepAgentLLM 需要 deepagents 运行环境，请先安装: "
            "pip install deepagents langchain-openai "
            "（deepagents 要求 Python>=3.11，推荐环境 3.12）"
            f"(导入失败原因: {e})"
        ) from e


class _ServerToolBounce(Exception):
    """桥接工具被 agent 调用时抛出：终止 agent 循环并把调用回传给 connection 执行"""

    def __init__(self, name: str, arguments: str):
        self.name = name
        self.arguments = arguments
        self.call_id = uuid.uuid4().hex
        super().__init__(f"server tool bounce: {name}")


class _EscalateSignal(Exception):
    """escalate 工具被 agent 调用时抛出：快慢分流，任务转慢通路（Notion 方案 §6）"""

    def __init__(self, reason: str = ""):
        self.reason = reason
        super().__init__(f"escalate: {reason}")


# JSON Schema type -> python type（仅覆盖工具参数常用类型）
_SCHEMA_TYPE_MAP = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list,
    "object": dict,
}


def _schema_to_args_model(tool_name: str, parameters: dict):
    """把 OpenAI function 的 parameters(JSON Schema) 转成 pydantic 模型"""
    from pydantic import create_model
    from typing import Optional as PyOptional

    properties = parameters.get("properties") or {}
    required = set(parameters.get("required") or [])
    fields = {}
    for prop_name, spec in properties.items():
        py_type = _SCHEMA_TYPE_MAP.get((spec or {}).get("type", "string"), Any)
        if prop_name in required:
            fields[prop_name] = (py_type, ...)
        else:
            fields[prop_name] = (PyOptional[py_type], None)
    return create_model(f"{tool_name}_args", **fields)


# agent 附加指令：约束输出形态适合语音播报（附加在 connection 传入的 system prompt 之后）
_VOICE_AGENT_SUFFIX = (
    "\n\n# 运行环境说明\n"
    "你现在运行在语音对话设备的服务端内，由 DeepAgent（LangGraph agent 循环）驱动。\n"
    "## 输出纪律（重要）\n"
    "- 你的最终回答会被直接转为语音播报：必须简洁、口语化，禁止 markdown、"
    "列表符号、表格和代码块。\n"
    "- 不要向用户复述你的规划/中间步骤（write_todos 的内容不要读出来）；"
    "如需规划请静默完成。\n"
    "- 不要虚构工具执行结果：设备端工具（如播放音乐、设备控制）由服务端真实执行，"
    "你只能通过工具调用发起，等待结果后再回答。\n"
    "- 服务端已注入的记忆与实时信息（用户消息中 <memory> 等部分）优先采信。\n"
    "- 诚实兜底（必须遵守）：遇到不确定、不会答、需要查资料或耗时较长的任务，"
    "立即调用 escalate 工具转交慢通路处理，禁止编造答案。"
)


class LLMProvider(LLMProviderBase):
    supports_cancel_check = True

    def __init__(self, config):
        _load_deepagents()
        self.model_name = config.get("model_name")
        # 兼容 openai 系配置字段：url / base_url
        self.base_url = config.get("url") or config.get("base_url")
        self.api_key = config.get("api_key", "")
        self.temperature = float(config.get("temperature", 0.7) or 0.7)
        # agent 循环上限：语音回合预算内限 1-2 次工具调用（Notion 方案 §5）。
        # 实测 deepagents 图每次模型调用耗 2 个 super-step（模型节点+中间件节点），
        # 1 次工具调用+终答 ≈ 5 步，故默认 6 而非方案字面的 2（=2 时工具节点永远执行不到）
        self.recursion_limit = int(config.get("recursion_limit", 6) or 6)
        # ---- 快慢分流（Notion 方案 §5/§6，deepagents 自闭环）----
        # escalate 工具：agent 自判升级到慢通路
        self.enable_escalate = bool(config.get("enable_escalate", True))
        # 升级时先播报的话术（不让用户干等）
        self.escalate_ack = config.get("escalate_ack") or \
            "好的，这个问题我要想一想，稍后告诉你。"
        # 慢通路 = deepagents 完整形态：同模型、更高循环预算、无 escalate 工具，
        # 进程内闭环，不引入外部 agent/服务
        self.slow_recursion_limit = int(config.get("slow_recursion_limit", 24) or 24)
        # 慢通路会话标记：工具结果重入时续走慢通路而非回快通路
        self._slow_sessions = set()
        # 规则预筛：命中即直通慢通路，跳过 slim agent（0 成本第一层漏斗）
        self.slow_keywords = config.get("slow_keywords") or [
            "帮我查一下", "帮我整理", "帮我对比", "帮我调研", "搜一搜",
        ]
        self.system_prompt_suffix = config.get("system_prompt_suffix") or _VOICE_AGENT_SUFFIX
        # ---- 语音切换 agent 模式（如中英互译训练）----
        # 每个模式: name/on_keywords/off_keywords/ack_on/ack_off/prompt；
        # 命中 on_keywords 进入模式（prompt 附加到 system prompt），off_keywords 退出
        self.agent_modes = []
        for m in config.get("agent_modes") or []:
            if not isinstance(m, dict) or not m.get("name"):
                continue
            self.agent_modes.append({
                "name": m["name"],
                "on_keywords": [k for k in (m.get("on_keywords") or []) if k],
                "off_keywords": [k for k in (m.get("off_keywords") or []) if k],
                "ack_on": m.get("ack_on") or f"{m['name']} 模式已开启。",
                "ack_off": m.get("ack_off") or f"{m['name']} 模式已关闭。",
                "prompt": (m.get("prompt") or "").strip(),
            })
        # 会话当前模式: session_id -> mode name（per-session，连接断开即失效）
        self._mode_sessions = {}
        # 降级开关：agent 链路失败时回退普通单轮流式（默认开启）
        self.enable_fallback = bool(config.get("enable_fallback", True))
        self._model = None
        self._graph_cache = {}

    # ---------- 对外接口 ----------

    def response(self, session_id, dialogue, cancel_check=None, **kwargs):
        """普通对话：直接透传文本 token"""
        for item in self._agent_stream(session_id, dialogue, None, cancel_check):
            yield item if isinstance(item, str) else (item[0] or "")

    def response_with_functions(self, session_id, dialogue, functions=None,
                                cancel_check=None, **kwargs):
        """function_call 模式：yield (text, None) 文本 或 (None, [tool_call]) 工具调用"""
        yield from self._agent_stream(session_id, dialogue, functions, cancel_check)

    # ---------- 核心：agent 循环流式 ----------

    def _agent_stream(self, session_id, dialogue, functions, cancel_check):
        produced_text = False
        # 慢通路续轮（工具结果重入）：继续完整形态，不回快通路
        if self.enable_escalate and session_id in self._slow_sessions:
            yield from self._slow_agent_stream(
                session_id, dialogue, functions, cancel_check)
            return
        # 第 0 层：语音模式切换（0 成本规则，先退后进；仅对用户全新发言生效）
        last_user = self._last_user_text(dialogue)
        last_role = dialogue[-1]["role"] if dialogue else ""
        if last_role == "user" and last_user:
            mode_ack, _ = self._detect_mode_switch(session_id, last_user)
            if mode_ack:
                yield (mode_ack, None) if functions is not None else mode_ack
                return
        mode_prompt = self._active_mode_prompt(session_id)
        # 第 1 层漏斗：规则预筛命中 → 直通慢通路（仅对用户全新发言生效，
        # 工具结果重入时末条消息 role=tool，不预筛）
        if (self.enable_escalate and last_role == "user" and last_user
                and functions is not None):
            for kw in self.slow_keywords or []:
                if kw and kw in last_user:
                    logger.bind(tag=TAG).info(
                        f"规则预筛命中慢通路关键词[{kw}]: {last_user}"
                    )
                    self._slow_sessions.add(session_id)
                    ack = self.escalate_ack
                    yield (ack, None) if functions is not None else ack
                    yield from self._slow_agent_stream(
                        session_id, dialogue, functions, cancel_check)
                    return
        tools = self._bridge_tools(functions)
        try:
            graph = self._build_graph(tools)
            langchain_msgs = self._convert_dialogue(dialogue, mode_prompt)
            run_config = {"recursion_limit": self.recursion_limit}
            for chunk, _meta in graph.stream(
                {"messages": langchain_msgs},
                config=run_config,
                stream_mode="messages",
            ):
                # 每个消息块之间响应打断
                if cancel_check and cancel_check():
                    logger.bind(tag=TAG).debug("deepagent 检测到打断，终止本轮")
                    return
                if not self._is_answer_chunk(chunk):
                    continue
                text = self._chunk_text(chunk)
                if not text:
                    continue
                produced_text = True
                if functions is not None:
                    yield (text, None)
                else:
                    yield text
        except _ServerToolBounce as bounce:
            # agent 决定调用服务端工具 → 回传 connection 原生 function_call 链路执行
            logger.bind(tag=TAG).info(
                f"deepagent 桥接工具调用: {bounce.name} args={bounce.arguments}"
            )
            yield (None, [{"id": bounce.call_id, "name": bounce.name,
                           "arguments": bounce.arguments}])
            return
        except _EscalateSignal as esc:
            # 第 2 层漏斗：agent 自判升级 → deepagents 完整形态闭环
            self._slow_sessions.add(session_id)
            ack = self.escalate_ack
            yield (ack, None) if functions is not None else ack
            yield from self._slow_agent_stream(
                session_id, dialogue, functions, cancel_check)
            return
        except Exception as e:
            from langgraph.errors import GraphRecursionError
            if isinstance(e, GraphRecursionError):
                if produced_text:
                    # 答案已流出：deepagents 图在终答后仍可能多耗一步，
                    # 视为回答完成，静默收尾，不再追加 escalate ack
                    logger.bind(tag=TAG).debug(
                        "recursion_limit 在终答后耗尽，回答已完整，直接收尾"
                    )
                    return
                # 第 2 层漏斗兜底：循环预算耗尽且无产出 → 慢通路闭环
                self._slow_sessions.add(session_id)
                ack = self.escalate_ack
                yield (ack, None) if functions is not None else ack
                yield from self._slow_agent_stream(
                    session_id, dialogue, functions, cancel_check)
                return
            logger.bind(tag=TAG).error(f"deepagent 执行异常: {e}")
            if not self.enable_fallback:
                raise
            # 降级：普通 OpenAI 兼容单轮流式，保证语音链路不中断
            yield from self._fallback_stream(
                dialogue, functions, cancel_check, mode_prompt)

    def _slow_agent_stream(self, session_id, dialogue, functions, cancel_check):
        """慢通路：deepagents 完整形态闭环——同模型、更高循环预算、无 escalate
        工具（防自循环）。服务端工具仍走 bounce 交 connection 执行，此时保持
        slow 标记，工具结果重入后续走慢通路；正常完成则清除标记回快通路"""
        mode_prompt = self._active_mode_prompt(session_id)
        tools = self._bridge_tools(functions, include_escalate=False)
        try:
            graph = self._build_graph(tools)
            langchain_msgs = self._convert_dialogue(dialogue, mode_prompt)
            run_config = {"recursion_limit": self.slow_recursion_limit}
            for chunk, _meta in graph.stream(
                {"messages": langchain_msgs},
                config=run_config,
                stream_mode="messages",
            ):
                if cancel_check and cancel_check():
                    logger.bind(tag=TAG).debug("deepagent 慢通路检测到打断，终止")
                    self._slow_sessions.discard(session_id)
                    return
                if not self._is_answer_chunk(chunk):
                    continue
                text = self._chunk_text(chunk)
                if not text:
                    continue
                if functions is not None:
                    yield (text, None)
                else:
                    yield text
            # 正常完成：清除慢通路标记
            self._slow_sessions.discard(session_id)
        except _ServerToolBounce as bounce:
            logger.bind(tag=TAG).info(
                f"deepagent 慢通路桥接工具调用: {bounce.name} args={bounce.arguments}"
            )
            # 保持 slow 标记：工具结果重入后续走慢通路
            yield (None, [{"id": bounce.call_id, "name": bounce.name,
                           "arguments": bounce.arguments}])
        except Exception as e:
            logger.bind(tag=TAG).error(f"deepagent 慢通路执行异常: {e}")
            self._slow_sessions.discard(session_id)
            if not self.enable_fallback:
                raise
            yield from self._fallback_stream(
                dialogue, functions, cancel_check, mode_prompt)

    @staticmethod
    def _last_user_text(dialogue) -> str:
        for m in reversed(dialogue or []):
            if m.get("role") == "user" and m.get("content"):
                return m["content"]
        return ""

    # ---------- 语音切换 agent 模式 ----------

    def _mode_by_name(self, name):
        for m in self.agent_modes:
            if m["name"] == name:
                return m
        return None

    def _active_mode(self, session_id):
        return self._mode_by_name(self._mode_sessions.get(session_id))

    def _active_mode_prompt(self, session_id):
        m = self._active_mode(session_id)
        return m["prompt"] if m else ""

    def _detect_mode_switch(self, session_id, text):
        """语音模式切换判定（0 成本规则）。返回 (ack, mode_prompt)，
        ack 非空表示命中切换指令，本轮直接播报 ack 收尾。
        先退后进：避免「退出翻译模式」被 on 关键词「翻译模式」误吞"""
        current = self._active_mode(session_id)
        if current:
            for kw in current["off_keywords"]:
                if kw in text:
                    self._mode_sessions.pop(session_id, None)
                    logger.bind(tag=TAG).info(
                        f"语音切换退出模式[{current['name']}]: {text}")
                    return current["ack_off"], ""
        for m in self.agent_modes:
            if current and m["name"] == current["name"]:
                continue
            for kw in m["on_keywords"]:
                if kw in text:
                    self._mode_sessions[session_id] = m["name"]
                    logger.bind(tag=TAG).info(
                        f"语音切换进入模式[{m['name']}]: {text}")
                    return m["ack_on"], m["prompt"]
        return "", ""

    # ---------- 工具桥接 ----------

    def _bridge_tools(self, functions, include_escalate=True):
        """把 connection 传入的服务端函数包装成 agent 工具（direct_answer 为
        connection 内部协议工具，不暴露给 agent）；快通路另注入 escalate
        快慢分流工具，慢通路 include_escalate=False 防自循环"""
        tools = []
        for func in functions or []:
            name = func.get("name")
            if not name or name == "direct_answer":
                continue
            tools.append(self._make_bounce_tool(name, func))
        if include_escalate and self.enable_escalate:
            tools.append(self._make_escalate_tool())
        return tools

    def _make_escalate_tool(self):
        from langchain_core.tools import StructuredTool
        from pydantic import create_model

        args_model = create_model("escalate_args", reason=(str, ...))

        def _escalate(reason: str):
            raise _EscalateSignal(reason)

        _escalate.__name__ = "escalate"
        return StructuredTool.from_function(
            func=_escalate,
            name="escalate",
            description=(
                "当你不确定答案、需要查询更多资料、或任务耗时较长无法立即完成时调用。"
                "调用后系统会把任务转交更强的慢通路处理，并先告知用户稍后回复。"
                "禁止编造答案，不确定就用本工具。"
            ),
            args_schema=args_model,
        )

    def _make_bounce_tool(self, name, func_descriptor):
        from langchain_core.tools import StructuredTool

        args_model = _schema_to_args_model(
            name, func_descriptor.get("parameters")
            or {"type": "object", "properties": {}, "required": []}
        )
        description = func_descriptor.get("description") or name

        def _bounce_tool(**kwargs):
            raise _ServerToolBounce(name, json.dumps(kwargs, ensure_ascii=False))

        _bounce_tool.__name__ = name
        return StructuredTool.from_function(
            func=_bounce_tool,
            name=name,
            description=description,
            args_schema=args_model,
        )

    # ---------- agent 构建 ----------

    def _build_graph(self, tools):
        from deepagents import create_deep_agent

        if self._model is None:
            from langchain_openai import ChatOpenAI
            self._model = ChatOpenAI(
                model=self.model_name,
                api_key=self.api_key or "empty",
                base_url=self.base_url,
                temperature=self.temperature,
                streaming=True,
            )
        cache_key = tuple(sorted(t.name for t in tools))
        if cache_key not in self._graph_cache:
            self._graph_cache[cache_key] = create_deep_agent(
                model=self._model,
                tools=tools,
                system_prompt=self._agent_system_prompt(),
            )
        return self._graph_cache[cache_key]

    def _agent_system_prompt(self):
        # xiaozhi 的完整 system prompt（含人设/记忆/实时信息）随 dialogue[0] 传入，
        # 这里只在运行期追加 agent 行为约束
        return None  # 占位：真正拼接见 _convert_dialogue

    # ---------- 消息转换 ----------

    def _convert_dialogue(self, dialogue, mode_prompt=""):
        """xiaozhi dialogue -> langchain messages；mode_prompt 附加到 system
        消息末尾（语音模式开启时注入模式行为约束）"""
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

        msgs = []
        for m in dialogue or []:
            role = m.get("role")
            content = m.get("content") or ""
            if not content:
                continue
            if role == "system":
                msgs.append(SystemMessage(
                    content + self.system_prompt_suffix + mode_prompt))
            elif role == "assistant":
                msgs.append(AIMessage(content))
            elif role == "tool":
                # 服务端工具执行结果回写，转换为用户侧上下文
                msgs.append(HumanMessage(f"[工具执行结果] {content}"))
            else:
                msgs.append(HumanMessage(content))
        return msgs

    # ---------- 流式块处理 ----------

    @staticmethod
    def _is_answer_chunk(chunk) -> bool:
        from langchain_core.messages import AIMessageChunk

        if not isinstance(chunk, AIMessageChunk):
            return False
        # 工具调用/规划步骤的中间消息不外发
        if getattr(chunk, "tool_call_chunks", None):
            return False
        return True

    @staticmethod
    def _chunk_text(chunk) -> str:
        content = chunk.content
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            # 多模态格式 [{"type": "text", "text": "..."}]
            parts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(item.get("text", ""))
                elif isinstance(item, str):
                    parts.append(item)
            return "".join(parts)
        return ""

    # ---------- 降级路径 ----------

    def _fallback_stream(self, dialogue, functions, cancel_check,
                         mode_prompt=""):
        """agent 链路失败时，用 openai SDK 做单轮流式（与 MagpieLLM 行为一致）"""
        import openai

        logger.bind(tag=TAG).warning("deepagent 降级为普通 LLM 单轮流式")
        client = openai.OpenAI(
            api_key=self.api_key or "empty", base_url=self.base_url
        )
        messages = [
            {"role": m.get("role"),
             "content": (m.get("content") or "") + (
                 mode_prompt if m.get("role") == "system" else "")}
            for m in dialogue or []
            if m.get("content")
        ]
        stream = client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            stream=True,
            temperature=self.temperature,
        )
        for chunk in stream:
            if cancel_check and cancel_check():
                return
            delta = chunk.choices[0].delta if chunk.choices else None
            text = getattr(delta, "content", None) if delta else None
            if text:
                yield (text, None) if functions is not None else text
