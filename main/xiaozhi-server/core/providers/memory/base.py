from abc import ABC, abstractmethod
from config.logger import setup_logging

TAG = __name__
logger = setup_logging()


class MemoryProviderBase(ABC):
    def __init__(self, config):
        self.config = config
        self.role_id = None

    def set_llm(self, llm):
        self.llm = llm

    @abstractmethod
    async def save_memory(self, msgs, session_id=None, role_id=None,
                          speaker=None):
        """Save a new memory for specific role and return memory ID.

        role_id: 可选的记忆 scope。显式传入时按该 scope 写入（如
        ``{device_id}:{speaker}`` 个人记忆），缺省回落设备级 self.role_id。
        speaker: 可选，本轮说话人名（供按消息过滤的 Provider 使用，
        避免 Provider 自行解析 scope key——设备 ID 可能含冒号）。
        """
        print("this is base func", msgs)

    @abstractmethod
    async def query_memory(self, query: str, role_id=None) -> str:
        """Query memories for specific role based on similarity.

        role_id: 可选的记忆 scope，语义同 save_memory。
        """
        return "please implement query method"

    def init_memory(self, role_id, llm, **kwargs):
        self.role_id = role_id
        self.llm = llm

    def _scope_key(self, role_id=None):
        """本次调用生效的记忆 role scope：显式传入优先，缺省回落设备级。

        scope 约定：设备级 = device_id（全部说话人共享）；个人级 =
        ``{device_id}:{speaker}``（声纹识别出的说话人独立记忆）。
        未识别说话人由调用方传 None 回落设备级——个人记忆只对已识别
        说话人累积，避免匿名噪音污染与 key 碎片化。
        """
        return role_id or self.role_id
