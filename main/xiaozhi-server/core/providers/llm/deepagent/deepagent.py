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
            f"(导入失败原因: {e})"
        ) from e


class _ServerToolBounce(Exception):
    """桥接工具被 agent 调用时抛出：终止 agent 循环并把调用回传给 connection 执行"""

    def __init__(self, name: str, arguments: str):
        self.name = name
        self.arguments = arguments
        self.call_id = uuid.uuid4().hex
        super().__init__(f"server tool bounce: {name}")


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
    "- 服务端已注入的记忆与实时信息（系统提示中 [memory] 等部分）优先采信。"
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
        # agent 循环上限：防止工具反复调用导致语音链路卡死
        self.recursion_limit = int(config.get("recursion_limit", 16) or 16)
        self.system_prompt_suffix = config.get("system_prompt_suffix") or _VOICE_AGENT_SUFFIX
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
        tools = self._bridge_tools(functions)
        try:
            graph = self._build_graph(tools)
            langchain_msgs = self._convert_dialogue(dialogue)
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
        except Exception as e:
            logger.bind(tag=TAG).error(f"deepagent 执行异常: {e}")
            if not self.enable_fallback:
                raise
            # 降级：普通 OpenAI 兼容单轮流式，保证语音链路不中断
            yield from self._fallback_stream(dialogue, functions, cancel_check)

    # ---------- 工具桥接 ----------

    def _bridge_tools(self, functions):
        """把 connection 传入的服务端函数包装成 agent 工具（direct_answer 为
        connection 内部协议工具，不暴露给 agent）"""
        tools = []
        for func in functions or []:
            name = func.get("name")
            if not name or name == "direct_answer":
                continue
            tools.append(self._make_bounce_tool(name, func))
        return tools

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

    def _convert_dialogue(self, dialogue):
        """xiaozhi dialogue -> langchain messages"""
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

        msgs = []
        for m in dialogue or []:
            role = m.get("role")
            content = m.get("content") or ""
            if not content:
                continue
            if role == "system":
                msgs.append(SystemMessage(content + self.system_prompt_suffix))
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

    def _fallback_stream(self, dialogue, functions, cancel_check):
        """agent 链路失败时，用 openai SDK 做单轮流式（与 MagpieLLM 行为一致）"""
        import openai

        logger.bind(tag=TAG).warning("deepagent 降级为普通 LLM 单轮流式")
        client = openai.OpenAI(
            api_key=self.api_key or "empty", base_url=self.base_url
        )
        messages = [
            {"role": m.get("role"), "content": m.get("content") or ""}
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
