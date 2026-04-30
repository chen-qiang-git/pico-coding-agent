"""Agent 运行时核心逻辑。

Pico 就是包在模型外面的控制循环：负责组 prompt、解析模型输出、
校验并执行工具、写 trace、更新工作记忆，以及在合适的时候停下来。
"""

# JSON 序列化/反序列化
import json
# 操作系统：读取环境变量
import os
# 正则表达式
import re
# 文本格式化
import textwrap
# UUID 生成
import uuid
# SHA256 哈希
import hashlib
# 时间测量
import time
# 数据类装饰器
from dataclasses import dataclass
# 日期时间
from datetime import datetime
# 路径操作
from pathlib import Path

# 导入内部模块
from . import memory as memorylib                     # 记忆系统
from .context_manager import ContextManager           # 上下文管理器
from .run_store import RunStore                       # 运行记录存储
from .task_state import TaskState                     # 任务状态
from . import tools as toolkit                        # 工具集
from .workspace import IGNORED_PATH_NAMES, MAX_HISTORY, WorkspaceContext, clip, now

# === 敏感信息脱敏相关常量 ===

# 敏感环境变量的名字特征（包含这些字符串的变量名会被脱敏）
SENSITIVE_ENV_NAME_MARKERS = ("API_KEY", "TOKEN", "SECRET", "PASSWORD")
# 脱敏后的占位符
REDACTED_VALUE = "<redacted>"
# 允许传递给 shell 的环境变量名单（只这些会透传给子进程）
DEFAULT_SHELL_ENV_ALLOWLIST = ("HOME", "LANG", "LC_ALL", "LC_CTYPE", "LOGNAME", "PATH", "PWD", "SHELL", "TERM", "TMPDIR", "TMP", "TEMP", "USER")

# === 功能开关和 Checkpoint 相关 ===

# 默认功能开关（记忆、相关记忆、上下文压缩、prompt 缓存）
DEFAULT_FEATURE_FLAGS = {
    "memory": True,
    "relevant_memory": True,
    "context_reduction": True,
    "prompt_cache": True,
}
# checkpoint 格式版本号
CHECKPOINT_SCHEMA_VERSION = "phase1-v1"
# checkpoint 状态：无 checkpoint
CHECKPOINT_NONE_STATUS = "no-checkpoint"
# checkpoint 状态：完全有效
CHECKPOINT_FULL_VALID_STATUS = "full-valid"
# checkpoint 状态：部分过期（文件有改动）
CHECKPOINT_PARTIAL_STALE_STATUS = "partial-stale"
# checkpoint 状态：工作区不匹配（换分支、环境变了）
CHECKPOINT_WORKSPACE_MISMATCH_STATUS = "workspace-mismatch"
# checkpoint 状态：格式版本不匹配
CHECKPOINT_SCHEMA_MISMATCH_STATUS = "schema-mismatch"

# === 长期记忆（持久记忆）相关 ===

# 英文：用户说"记住/保存/记录"时，触发长期记忆提取
DURABLE_MEMORY_INTENT_PATTERN = re.compile(r"(?i)\b(capture|remember|save|store|persist|note)\b")
# 中文：用户说"记住/保存/记录/沉淀/长期记忆/持久记忆"时，触发长期记忆提取
DURABLE_MEMORY_INTENT_ZH_PATTERN = re.compile(r"(记住|保存|记录|沉淀|长期记忆|持久记忆)")
# 长期记忆的行格式（topic: 内容），支持英文和中文
DURABLE_MEMORY_LINE_PATTERNS = (
    # 英文格式
    ("project-conventions", re.compile(r"(?i)^Project convention:\s*(.+)$")),
    ("key-decisions", re.compile(r"(?i)^Decision:\s*(.+)$")),
    ("dependency-facts", re.compile(r"(?i)^Dependency:\s*(.+)$")),
    ("user-preferences", re.compile(r"(?i)^Preference:\s*(.+)$")),
    # 中文格式
    ("project-conventions", re.compile(r"^项目约定：\s*(.+)$")),
    ("key-decisions", re.compile(r"^决策：\s*(.+)$")),
    ("dependency-facts", re.compile(r"^依赖：\s*(.+)$")),
    ("user-preferences", re.compile(r"^偏好：\s*(.+)$")),
)

# 敏感信息检测正则：检测 api_key/token/secret/password 等关键字，以及 sk- 开头的字符串
SECRET_SHAPED_TEXT_PATTERN = re.compile(r"(?i)(\b(api[_ -]?key|token|secret|password)\b|sk-[A-Za-z0-9_-]{6,})")


# === PromptPrefix：保存"前缀"的哈希值和指纹，用于缓存管理 ===

@dataclass
class PromptPrefix:
    """prefix 除了文本本身，还带一小份元数据，这样 runtime 才能明确判断 prefix 是否可以复用。"""
    text: str                                   # prefix 的完整文本内容
    hash: str                                   # prefix 文本的 SHA256 哈希（用于 prompt cache key）
    workspace_fingerprint: str                  # workspace 的指纹（用于判断是否需要重建 prefix）
    tool_signature: str                         # 工具签名哈希（用于判断工具集是否变了）
    built_at: str                               # 构建时间（ISO 格式）


# === SessionStore：会话持久化 ===

class SessionStore:
    """把 agent 的会话（history + memory）保存到本地磁盘 JSON 文件。"""
    def __init__(self, root):
        self.root = Path(root)                  # 保存目录，如 .pico/sessions/
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, session_id):
        """返回 session_id 对应的文件路径。"""
        return self.root / f"{session_id}.json"

    def save(self, session):
        """把 session 对象（dict）序列化成 JSON 写入磁盘。"""
        path = self.path(session["id"])
        path.write_text(json.dumps(session, indent=2), encoding="utf-8")
        return path

    def load(self, session_id):
        """从磁盘读取 session JSON 并反序列化。"""
        return json.loads(self.path(session_id).read_text(encoding="utf-8"))

    def latest(self):
        """返回最新的 session 文件名（不含扩展名），没有则返回 None。"""
        files = sorted(self.root.glob("*.json"), key=lambda path: path.stat().st_mtime)
        return files[-1].stem if files else None


# === Pico：核心 Agent 类 ===

class Pico:
    """Agent 运行时核心。

    负责：组 prompt、调用模型、解析输出、执行工具、管理记忆、处理 checkpoint。
    """

    def __init__(
        self,
        model_client,                          # 模型客户端（OpenAI/Ollama/Anthropic）
        workspace,                             # WorkspaceContext 实例
        session_store,                         # SessionStore 实例
        session=None,                          # 可选：传入已有 session dict 用于恢复
        run_store=None,                        # 可选：RunStore 实例
        approval_policy="ask",                 # 审批模式："ask"(询问)|"auto"(自动)|"never"(禁止)
        max_steps=6,                           # 单次 ask 中最大工具调用轮数
        max_new_tokens=512,                     # 单次模型输出最大 token 数
        depth=0,                               # 嵌套深度（用于 delegate 递归）
        max_depth=1,                            # 最大嵌套深度
        read_only=False,                        # 只读模式（禁止任何写操作）
        shell_env_allowlist=None,               # 额外允许传递给 shell 的环境变量
        secret_env_names=None,                  # 需要脱敏的环境变量名
        feature_flags=None,                     # 功能开关覆盖
    ):
        self.model_client = model_client        # 模型客户端
        self.workspace = workspace              # 工作区快照
        self.root = Path(workspace.repo_root)   # 仓库根目录路径
        self.session_store = session_store       # 会话持久化
        self.approval_policy = approval_policy   # 审批模式
        self.max_steps = max_steps              # 最大工具调用轮数
        self.max_new_tokens = max_new_tokens    # 最大输出 token
        self.depth = depth                      # 当前嵌套深度
        self.max_depth = max_depth              # 最大嵌套深度
        self.read_only = read_only              # 只读模式

        # shell 环境变量白名单：只有这些变量会透传给 subprocess
        self.shell_env_allowlist = tuple(shell_env_allowlist or DEFAULT_SHELL_ENV_ALLOWLIST)
        # 脱敏环境变量名单（转大写集合）
        self.secret_env_names = {str(name).upper() for name in (secret_env_names or ())}
        # 功能开关
        self.feature_flags = dict(DEFAULT_FEATURE_FLAGS)
        if feature_flags:
            self.feature_flags.update({str(key): bool(value) for key, value in feature_flags.items()})

        # 运行记录存储目录：.pico/runs/<run_id>/
        self.run_store = run_store or RunStore(Path(workspace.repo_root) / ".pico" / "runs")

        # 创建或恢复 session
        # session 是 dict，包含 id、history（对话历史）、memory（记忆）三个核心字段
        self.session = session or {
            "id": datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6],
            "created_at": now(),
            "workspace_root": workspace.repo_root,
            "history": [],                      # 对话历史，每轮 user/assistant/tool 消息
            "memory": memorylib.default_memory_state(),  # 记忆状态
        }
        self._ensure_session_shape()           # 确保 session 结构完整

        # 记忆系统：用 LayeredMemory 包装 session["memory"]
        self.memory = memorylib.LayeredMemory(
            self.session.setdefault("memory", memorylib.default_memory_state()),
            workspace_root=self.root,
        )
        self.session["memory"] = self.memory.to_dict()

        # 构建工具注册表（所有可用工具的 schema + run 函数）
        self.tools = self.build_tools()

        # 构建初始 prefix（系统提示 + 工作区信息）
        self.prefix_state = self.build_prefix()
        self.prefix = self.prefix_state.text

        # 上下文管理器：负责裁剪 history/memory 等，控制 token 长度
        self.context_manager = ContextManager(self)

        # 评估恢复状态：检查 checkpoint 是否过期、runtime identity 是否匹配
        self.resume_state = self.evaluate_resume_state()

        # 持久化 session 到磁盘
        self.session_path = self.session_store.save(self.session)

        # 当前任务状态
        self.current_task_state = None
        self.current_run_dir = None

        # 上一轮 prompt 和 completion 的元数据
        self.last_prompt_metadata = {}
        self.last_completion_metadata = {}

        # 上一轮长期记忆操作结果
        self.last_durable_promotions = []
        self.last_durable_rejections = []
        self.last_durable_superseded = []

        # 上一轮工具执行结果元数据
        self._last_tool_result_metadata = {}

        # 上一轮 prefix 刷新状态
        self._last_prefix_refresh = {
            "workspace_changed": False,
            "prefix_changed": False,
        }

    @classmethod
    def from_session(cls, model_client, workspace, session_store, session_id, **kwargs):
        """从已有 session 恢复 Pico 实例（用于 --resume 场景）。"""
        return cls(
            model_client=model_client,
            workspace=workspace,
            session_store=session_store,
            session=session_store.load(session_id),  # 从磁盘加载
            **kwargs,
        )

    def _ensure_session_shape(self):
        """确保 session dict 有完整的 key，防止读取损坏/旧格式的 session 文件时报错。"""
        self.session.setdefault("history", [])
        self.session.setdefault("memory", memorylib.default_memory_state())
        checkpoints = self.session.setdefault("checkpoints", {})
        if not isinstance(checkpoints, dict):
            checkpoints = {}
            self.session["checkpoints"] = checkpoints
        checkpoints.setdefault("current_id", "")
        checkpoints.setdefault("items", {})
        runtime_identity = self.session.setdefault("runtime_identity", {})
        if not isinstance(runtime_identity, dict):
            self.session["runtime_identity"] = {}
        resume_state = self.session.setdefault("resume_state", {})
        if not isinstance(resume_state, dict):
            self.session["resume_state"] = {}

    def current_runtime_identity(self):
        """返回当前 runtime 的身份快照：用于判断 session 恢复后环境有没有变。

        包含：session_id、cwd、model、approval_policy、workspace_fingerprint、tool_signature 等。
        """
        return {
            "session_id": self.session.get("id", ""),
            "cwd": str(self.root),
            "model": str(getattr(self.model_client, "model", "")),
            "model_client": self.model_client.__class__.__name__,
            "approval_policy": self.approval_policy,
            "read_only": bool(self.read_only),
            "max_steps": int(self.max_steps),
            "max_new_tokens": int(self.max_new_tokens),
            "feature_flags": dict(self.feature_flags),
            "shell_env_allowlist": list(self.shell_env_allowlist),
            "workspace_fingerprint": getattr(getattr(self, "prefix_state", None), "workspace_fingerprint", self.workspace.fingerprint()),
            "tool_signature": self.tool_signature(),
        }

    # === Checkpoint 相关 ===

    def checkpoint_state(self):
        """返回 checkpoint 字典的引用。"""
        self._ensure_session_shape()
        return self.session["checkpoints"]

    def current_checkpoint(self):
        """返回当前激活的 checkpoint（如果有）。"""
        state = self.checkpoint_state()
        checkpoint_id = str(state.get("current_id", "")).strip()
        if not checkpoint_id:
            return None
        return state.get("items", {}).get(checkpoint_id)

    def invalidate_stale_memory(self):
        """使工作记忆里过期的文件摘要失效（文件在外面的改动导致摘要不再准确）。"""
        invalidated = self.memory.invalidate_stale_file_summaries()
        self.session["memory"] = self.memory.to_dict()
        return invalidated

    def evaluate_resume_state(self):
        """评估 session 恢复后的状态：checkpoint 是否过期、runtime identity 是否匹配。

        返回值：
        - status: no-checkpoint | full-valid | partial-stale | workspace-mismatch | schema-mismatch
        - stale_paths: 文件内容在外界发生变化的路径列表
        - runtime_identity_mismatch_fields: runtime identity 中不匹配的字段列表
        - stale_summary_invalidations: 失效摘要的数量
        """
        previous_resume_state = dict(self.session.get("resume_state", {}) or {})
        invalidated = self.invalidate_stale_memory()
        checkpoint = self.current_checkpoint()
        status = CHECKPOINT_NONE_STATUS
        stale_paths = list(invalidated)
        mismatch_fields = []

        if checkpoint:
            # 检查 checkpoint 格式版本
            if checkpoint.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
                status = CHECKPOINT_SCHEMA_MISMATCH_STATUS
            else:
                # 检查关键文件是否有变化
                for item in checkpoint.get("key_files", []):
                    path = str(item.get("path", "")).strip()
                    if not path:
                        continue
                    expected = item.get("freshness")
                    current = memorylib.file_freshness(path, self.root)
                    if expected != current and path not in stale_paths:
                        stale_paths.append(path)

                # 检查 runtime identity 是否匹配
                saved_identity = dict(checkpoint.get("runtime_identity", {}) or self.session.get("runtime_identity", {}) or {})
                current_identity = self.current_runtime_identity()
                identity_keys = (
                    "cwd", "model", "model_client", "approval_policy",
                    "read_only", "max_steps", "max_new_tokens",
                    "feature_flags", "shell_env_allowlist",
                    "workspace_fingerprint", "tool_signature",
                )
                for key in identity_keys:
                    if key not in saved_identity:
                        continue
                    if saved_identity.get(key) != current_identity.get(key):
                        mismatch_fields.append(key)
                mismatch_fields.sort()

                # 综合判断状态
                if stale_paths:
                    status = CHECKPOINT_PARTIAL_STALE_STATUS
                elif mismatch_fields:
                    status = CHECKPOINT_WORKSPACE_MISMATCH_STATUS
                else:
                    status = CHECKPOINT_FULL_VALID_STATUS

        resume_state = {
            "status": status,
            "stale_paths": stale_paths,
            "runtime_identity_mismatch_fields": mismatch_fields,
            "stale_summary_invalidations": max(
                len(invalidated),
                int(previous_resume_state.get("stale_summary_invalidations", 0))
                if status == CHECKPOINT_PARTIAL_STALE_STATUS
                else 0,
            ),
        }
        self.session["resume_state"] = resume_state
        self.session["runtime_identity"] = self.current_runtime_identity()
        return resume_state

    def render_checkpoint_text(self):
        """把 checkpoint 渲染成人类可读的文本，用于塞进 prompt。"""
        checkpoint = self.current_checkpoint()
        if not checkpoint:
            return ""
        lines = [
            "Task checkpoint:",
            f"- Resume status: {self.resume_state.get('status', CHECKPOINT_NONE_STATUS)}",
            f"- Current goal: {checkpoint.get('current_goal', '-') or '-'}",
            f"- Current blocker: {checkpoint.get('current_blocker', '-') or '-'}",
            f"- Next step: {checkpoint.get('next_step', '-') or '-'}",
        ]
        key_files = [str(item.get("path", "")).strip() for item in checkpoint.get("key_files", []) if str(item.get("path", "")).strip()]
        lines.append(f"- Key files: {', '.join(key_files) or '-'}")
        if checkpoint.get("completed"):
            lines.append("- Completed: " + " | ".join(str(item) for item in checkpoint.get("completed", [])))
        if checkpoint.get("excluded"):
            lines.append("- Excluded: " + " | ".join(str(item) for item in checkpoint.get("excluded", [])))
        if self.resume_state.get("stale_paths"):
            lines.append("- Stale paths: " + ", ".join(self.resume_state["stale_paths"]))
        summary = str(checkpoint.get("summary", "")).strip()
        if summary:
            lines.append(f"- Summary: {summary}")
        return "\n".join(lines)

    @staticmethod
    def remember(bucket, item, limit):
        """把 item 加入 bucket，如果超长就删除最旧的。

        这是一个通用工具，用于 recent_files 等固定容量列表。
        """
        if not item:
            return
        if item in bucket:
            bucket.remove(item)
        bucket.append(item)
        del bucket[:-limit]

    # === 工具构建 ===

    def build_tools(self):
        """构建工具注册表（字典：tool_name -> {schema, run, risky, description}）。"""
        return toolkit.build_tool_registry(self)

    def tool_signature(self):
        """计算工具集的签名哈希：把所有工具的 schema/risky/description 打包算 SHA256。

        用于判断工具集是否变了（变了就要重建 prefix）。
        """
        payload = []
        for name in sorted(self.tools):
            tool = self.tools[name]
            payload.append(
                {
                    "name": name,
                    "schema": tool["schema"],
                    "risky": tool["risky"],
                    "description": tool["description"],
                }
            )
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def build_prefix(self):
        """构建 prefix（系统提示 + 工具描述 + 工作区信息）。

        这是每次发送给 LLM 的"固定前缀"，包含：
        1. pico 的身份和基本规则
        2. 所有可用工具的签名和使用示例
        3. 当前 workspace 的快照（cwd、branch、recent commits 等）

        返回 PromptPrefix 对象，包含文本和元数据（hash、fingerprint、tool_signature）。
        """
        # 生成工具描述文本
        tool_lines = []
        for name, tool in self.tools.items():
            fields = ", ".join(f"{key}: {value}" for key, value in tool["schema"].items())
            risk = "approval required" if tool["risky"] else "safe"
            tool_lines.append(f"- {name}({fields}) [{risk}] {tool['description']}")
        tool_text = "\n".join(tool_lines)

        # 使用示例
        examples = "\n".join(
            [
                '<tool>{"name":"list_files","args":{"path":"."}}</tool>',
                '<tool>{"name":"read_file","args":{"path":"README.md","start":1,"end":80}}</tool>',
                '<tool name="write_file" path="binary_search.py"><content>def binary_search(nums, target):\n    return -1\n</content></tool>',
                '<tool name="patch_file" path="binary_search.py"><old_text>return -1</old_text><new_text>return mid</new_text></tool>',
                '<tool>{"name":"run_shell","args":{"command":"uv run --with pytest python -m pytest -q","timeout":20}}</tool>',
                "<final>Done.</final>",
            ]
        )

        # 组装完整 prefix
        text = textwrap.dedent(
            f"""\
            You are pico, a small local coding agent working inside a local repository.

            Rules:
            - Use tools instead of guessing about the workspace.
            - Return exactly one <tool>...</tool> or one <final>...</final>.
            - Tool calls must look like:
              <tool>{{"name":"tool_name","args":{{...}}}}</tool>
            - For write_file and patch_file with multi-line text, prefer XML style:
              <tool name="write_file" path="file.py"><content>...</content></tool>
            - Final answers must look like:
              <final>your answer</final>
            - Never invent tool results.
            - Keep answers concise and concrete.
            - If the user asks you to create or update a specific file and the path is clear, use write_file or patch_file instead of repeatedly listing files.
            - Before writing tests for existing code, read the implementation first.
            - When writing tests, match the current implementation unless the user explicitly asked you to change the code.
            - New files should be complete and runnable, including obvious imports.
            - Do not repeat the same tool call with the same arguments if it did not help. Choose a different tool or return a final answer.
            - Required tool arguments must not be empty. Do not call read_file, write_file, patch_file, run_shell, or delegate with args={{}}.

            Tools:
            {tool_text}

            Valid response examples:
            {examples}

            {self.workspace.text()}
            """
        ).strip()

        return PromptPrefix(
            text=text,
            hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            workspace_fingerprint=self.workspace.fingerprint(),
            tool_signature=self.tool_signature(),
            built_at=now(),
        )

    def _apply_prefix_state(self, prefix_state):
        """应用新的 prefix_state（更新 prefix_state 和 prefix 属性）。"""
        self.prefix_state = prefix_state
        self.prefix = prefix_state.text

    def refresh_prefix(self, force=False):
        """检查 workspace 状态是否变了，决定是否重建 prefix。

        流程：
        1. 计算当前 workspace 的 fingerprint
        2. 和之前保存的 fingerprint 对比
        3. 如果变了（或 force=True），重建 prefix

        返回：{workspace_changed, prefix_changed}
        """
        previous_hash = getattr(getattr(self, "prefix_state", None), "hash", None)
        previous_workspace_fingerprint = getattr(getattr(self, "prefix_state", None), "workspace_fingerprint", None)

        # 重新构建 workspace（执行 git 命令获取最新状态）
        refreshed_workspace = WorkspaceContext.build(self.root)
        refreshed_workspace_fingerprint = refreshed_workspace.fingerprint()
        workspace_changed = force or refreshed_workspace_fingerprint != previous_workspace_fingerprint

        if workspace_changed:
            self.workspace = refreshed_workspace

        # 只有 workspace 变了、强制刷新、或之前没有 hash，才重建 prefix
        prefix_state = self.build_prefix() if workspace_changed or force or previous_hash is None else self.prefix_state
        prefix_changed = force or previous_hash != prefix_state.hash

        if prefix_changed:
            self._apply_prefix_state(prefix_state)

        self._last_prefix_refresh = {
            "workspace_changed": workspace_changed,
            "prefix_changed": prefix_changed,
        }
        return dict(self._last_prefix_refresh)

    # === 记忆相关 ===

    def memory_text(self):
        """返回记忆渲染文本（用于调试和 /memory 命令）。"""
        return self.memory.render_memory_text()

    def history_text(self):
        """返回历史记录渲染文本（用于调试）。"""
        history = self.session["history"]
        if not history:
            return "- empty"

        lines = []
        seen_reads = set()
        recent_start = max(0, len(history) - 6)

        for index, item in enumerate(history):
            recent = index >= recent_start

            # 跳过重复的旧文件读操作（只保留最后一次读）
            if item["role"] == "tool" and item["name"] == "read_file" and not recent:
                path = str(item["args"].get("path", ""))
                if path in seen_reads:
                    continue
                seen_reads.add(path)

            if item["role"] == "tool":
                limit = 900 if recent else 180
                lines.append(f"[tool:{item['name']}] {json.dumps(item['args'], sort_keys=True)}")
                lines.append(clip(item["content"], limit))
            else:
                limit = 900 if recent else 220
                lines.append(f"[{item['role']}] {clip(item['content'], limit)}")

        return clip("\n".join(lines), MAX_HISTORY)

    def feature_enabled(self, name):
        """检查某个功能开关是否启用。"""
        return bool(self.feature_flags.get(str(name), False))

    # === Prompt 构建和记录 ===

    def prompt(self, user_message):
        """构建 prompt（快捷方法）。"""
        prompt, _ = self._build_prompt_and_metadata(user_message)
        return prompt

    def record(self, item):
        """把一条消息（user/assistant/tool）加入 history 并保存 session。"""
        self.session["history"].append(item)
        self.session_path = self.session_store.save(self.session)

    # === 敏感信息脱敏 ===

    @staticmethod
    def looks_sensitive_env_name(name):
        """判断环境变量名是否看起来像敏感信息（包含 API_KEY、TOKEN 等关键字）。"""
        upper = str(name).upper()
        return any(upper == marker or upper.endswith(marker) or upper.endswith(f"_{marker}") for marker in SENSITIVE_ENV_NAME_MARKERS)

    def is_secret_env_name(self, name):
        """判断环境变量名是否需要脱敏（显式配置或名字特征匹配）。"""
        upper = str(name).upper()
        return upper in self.secret_env_names or self.looks_sensitive_env_name(upper)

    def configured_secret_env_items(self):
        """返回所有已配置的敏感环境变量（key, value）对列表。"""
        items = [
            (name, value)
            for name, value in os.environ.items()
            if str(name).upper() in self.secret_env_names and value
        ]
        items.sort(key=lambda item: item[0])
        return items

    def detected_secret_env_items(self):
        """返回所有检测到的敏感环境变量（key, value）对列表（包含名字特征匹配的）。"""
        items = [
            (name, value)
            for name, value in os.environ.items()
            if self.is_secret_env_name(name) and value
        ]
        items.sort(key=lambda item: item[0])
        return items

    def secret_env_summary(self):
        """返回敏感环境变量摘要（用于 trace/report）。"""
        names = [name for name, _ in self.configured_secret_env_items()]
        return {
            "secret_env_count": len(names),
            "secret_env_names": names,
        }

    def detected_secret_env_summary(self):
        """返回检测到的敏感环境变量摘要。"""
        names = [name for name, _ in self.detected_secret_env_items()]
        return {
            "secret_env_count": len(names),
            "secret_env_names": names,
        }

    def redact_text(self, text):
        """在文本中把敏感 value 替换成占位符 <redacted>。"""
        text = str(text)
        for _, value in sorted(self.detected_secret_env_items(), key=lambda item: len(item[1]), reverse=True):
            text = text.replace(value, REDACTED_VALUE)
        return text

    def redact_artifact(self, value, key=None):
        """递归地对 dict/list/tuple/str 中的敏感信息进行脱敏。"""
        if key and self.is_secret_env_name(key):
            return REDACTED_VALUE
        if isinstance(value, dict):
            return {
                str(item_key): self.redact_artifact(item_value, key=item_key)
                for item_key, item_value in value.items()
            }
        if isinstance(value, list):
            return [self.redact_artifact(item, key=key) for item in value]
        if isinstance(value, tuple):
            return [self.redact_artifact(item, key=key) for item in value]
        if isinstance(value, str):
            redacted = self.redact_text(value)
            return redacted
        return value

    # === Shell 环境变量 ===

    def shell_env(self):
        """返回传递给 subprocess 的环境变量字典（只包含白名单中的变量 + PWD + PATH）。"""
        env = {
            name: os.environ[name]
            for name in self.shell_env_allowlist
            if name in os.environ
        }
        env["PWD"] = str(self.root)
        if "PATH" not in env and os.environ.get("PATH"):
            env["PATH"] = os.environ["PATH"]
        return env

    def prompt_metadata(self, user_message, prompt):
        """获取 prompt 元数据（快捷方法）。"""
        _, metadata = self._build_prompt_and_metadata(user_message)
        return metadata

    def _build_prompt_and_metadata(self, user_message):
        """组装完整 prompt 并收集元数据。

        流程：
        1. refresh_prefix() - 检查是否需要重建 prefix
        2. evaluate_resume_state() - 检查 checkpoint 状态
        3. context_manager.build() - 组装最终 prompt（prefix + memory + history + 当前请求）

        返回：(prompt字符串, 元数据dict)
        """
        # 1. 检查 prefix 是否需要刷新
        refresh = self.refresh_prefix()
        # 2. 检查 checkpoint 状态
        self.resume_state = self.evaluate_resume_state()
        # 3. 组装 prompt
        prompt, metadata = self.context_manager.build(user_message)

        # 收集这轮 prompt 的所有元数据（用于 trace/report）
        metadata.update(
            {
                # 各部分字符数
                "prefix_chars": len(self.prefix),
                "workspace_chars": len(self.workspace.text()),
                "memory_chars": len(self.memory_text()),
                "history_chars": len(self.history_text()),
                "request_chars": len(user_message),
                # 工具信息
                "tool_count": len(self.tools),
                "workspace_docs": len(self.workspace.project_docs),
                "recent_commits": len(self.workspace.recent_commits),
                # 缓存相关
                "prefix_hash": self.prefix_state.hash,
                "prompt_cache_key": self.prefix_state.hash,        # 发送给 LLM 的 cache key
                "workspace_fingerprint": self.prefix_state.workspace_fingerprint,
                "tool_signature": self.prefix_state.tool_signature,
                # 刷新状态
                "workspace_changed": refresh["workspace_changed"],
                "prefix_changed": refresh["prefix_changed"],
                "prompt_cache_supported": bool(getattr(self.model_client, "supports_prompt_cache", False)),
                # 恢复状态
                "resume_status": self.resume_state.get("status", CHECKPOINT_NONE_STATUS),
                "stale_summary_invalidations": int(self.resume_state.get("stale_summary_invalidations", 0)),
                "stale_paths": list(self.resume_state.get("stale_paths", [])),
                "runtime_identity_mismatch_fields": list(self.resume_state.get("runtime_identity_mismatch_fields", [])),
            }
        )
        # 加上敏感环境变量摘要
        metadata.update(self.detected_secret_env_summary())
        return prompt, metadata

    # === Trace / Report ===

    def emit_trace(self, task_state, event, payload=None):
        """写入一条 trace 事件（运行中的逐事件时间线）。"""
        payload = self.redact_artifact(payload or {})
        payload["event"] = event
        payload["created_at"] = now()
        self.run_store.append_trace(task_state, payload)
        return payload

    def capture_workspace_snapshot(self):
        """对整个 workspace 拍快照：计算每个文件的 SHA256。

        用于 diff：执行危险操作前后对比，知道改了哪些文件。
        """
        snapshot = {}
        for path in self.root.rglob("*"):
            try:
                relative_parts = path.relative_to(self.root).parts
            except ValueError:
                continue
            if any(part in IGNORED_PATH_NAMES for part in relative_parts):
                continue
            if not path.is_file():
                continue
            try:
                snapshot[path.relative_to(self.root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
            except Exception:
                continue
        return snapshot

    @staticmethod
    def diff_workspace_snapshots(before, after):
        """对比两个 workspace 快照，返回变化的文件路径和摘要。"""
        changed_paths = []
        summaries = []
        all_paths = sorted(set(before) | set(after))
        for path in all_paths:
            if before.get(path) == after.get(path):
                continue
            changed_paths.append(path)
            if path not in before:
                summaries.append(f"created:{path}")
            elif path not in after:
                summaries.append(f"deleted:{path}")
            else:
                summaries.append(f"modified:{path}")
        return changed_paths, summaries

    def create_checkpoint(self, task_state, user_message, trigger):
        """创建 checkpoint：保存当前任务状态，用于可能的恢复。

        checkpoint 包含：当前目标、下一步、关键文件、文件 freshness、runtime identity 等。
        """
        state = self.checkpoint_state()
        current = self.current_checkpoint()
        checkpoint_id = "ckpt_" + uuid.uuid4().hex[:8]

        key_files = []
        freshness = {}
        for path in self.memory.to_dict()["working"]["recent_files"]:
            file_freshness = memorylib.file_freshness(path, self.root)
            freshness[path] = file_freshness
            key_files.append({"path": path, "freshness": file_freshness})

        checkpoint = {
            "checkpoint_id": checkpoint_id,
            "parent_checkpoint_id": current.get("checkpoint_id", "") if current else "",
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "created_at": now(),
            "current_goal": str(user_message),
            "completed": [task_state.final_answer] if task_state.final_answer else [],
            "excluded": [],
            "current_blocker": "" if str(task_state.stop_reason or "") in ("", "final_answer_returned") else str(task_state.stop_reason),
            "next_step": self.infer_next_step(task_state),
            "key_files": key_files,
            "freshness": freshness,
            "summary": f"{trigger}: {clip(str(user_message), 120)}",
            "runtime_identity": self.current_runtime_identity(),
        }
        state["items"][checkpoint_id] = checkpoint
        state["current_id"] = checkpoint_id
        task_state.checkpoint_id = checkpoint_id
        self.session["runtime_identity"] = checkpoint["runtime_identity"]
        self.session_path = self.session_store.save(self.session)
        return checkpoint

    def infer_next_step(self, task_state):
        """根据任务状态推断下一步（用于 checkpoint 的 next_step）。"""
        if task_state.status == "completed":
            return "No next step recorded."
        if task_state.stop_reason == "step_limit_reached":
            return "Resume from the latest checkpoint and continue the task."
        if task_state.last_tool:
            return f"Decide the next action after {task_state.last_tool}."
        return "Continue the task from the latest checkpoint."

    # === 记忆更新----也就是写到记忆里面 ===

    def update_memory_after_tool(self, name, args, result):
        """在工具执行后，把少量高价值信息沉淀到 working memory。

        原则：
        - 读文件：生成摘要、记录最近读过
        - 写文件/patch：让旧摘要失效（因为文件可能被改坏了）
        """
        if not self.feature_enabled("memory"):
            return
        path = args.get("path")
        if not path:
            return

        canonical_path = self.memory.canonical_path(path)

        # 读写文件都记入 recent_files
        if name in {"read_file", "write_file", "patch_file"}:
            self.memory.remember_file(canonical_path)

        # 读文件：生成摘要、记笔记
        if name == "read_file":
            summary = memorylib.summarize_read_result(result)
            self.memory.set_file_summary(canonical_path, summary)
            self.memory.append_note(summary, tags=(canonical_path,), source=canonical_path)
        # 写/patch：让旧摘要失效
        elif name in {"write_file", "patch_file"}:
            self.memory.invalidate_file_summary(canonical_path)

    def note_tool(self, name, args, result):
        """工具执行后的记忆更新（简化调用）。"""
        self.update_memory_after_tool(name, args, result)

    def record_process_note_for_tool(self, name, metadata):
        """记录工具执行过程的笔记（如 partial_success、error、rejected）。"""
        status = str(metadata.get("tool_status", "")).strip()
        if status not in {"partial_success", "error", "rejected"}:
            return
        affected_paths = [str(path).strip() for path in metadata.get("affected_paths", []) if str(path).strip()]
        path_text = ", ".join(affected_paths) or "workspace"
        if status == "partial_success":
            text = f"{name} partial_success on {path_text}; inspect diff before retry"
        elif status == "error":
            text = f"{name} error on {path_text}; check the failure before retry"
        else:
            text = f"{name} rejected; choose a different action before retry"
        tags = ["process", status, *affected_paths]
        self.memory.append_note(text, tags=tuple(tags), source=name, kind="process")
        self.session["memory"] = self.memory.to_dict()

    # === 长期记忆 ===

    def reject_durable_reason(self, note_text):
        """判断某条笔记是否应该被拒绝进入长期记忆。

        拒绝原因：
        - 空内容
        - 包含敏感信息特征（API key 等）
        - 看起来像 transient 任务状态（当前目标、下一步等）
        - 太长/太嘈杂（stdout/stderr/traceback）
        """
        text = str(note_text or "").strip()
        lowered = text.lower()
        if not text:
            return "empty"
        if REDACTED_VALUE in text or SECRET_SHAPED_TEXT_PATTERN.search(text):
            return "secret_shaped"
        checkpoint_like_prefixes = (
            "current goal", "current blocker", "next step", "current phase",
            "key files", "freshness", "当前目标", "当前卡点", "下一步",
            "当前阶段", "关键文件", "已完成", "已排除",
        )
        if any(lowered.startswith(prefix) for prefix in checkpoint_like_prefixes):
            return "transient_task_state"
        if re.search(r"(?i)\b(stdout|stderr|traceback|exit_code)\b", text) or len(text) > 220:
            return "noisy_output"
        return ""

    def extract_durable_promotions(self, user_message, final_answer):
        """从 final_answer 中提取符合格式的长期记忆条目。

        格式：topic: 内容（如 "Project convention: 使用 uv 管理依赖"）

        返回：(promotions列表, rejections列表)
        """
        user_text = str(user_message or "")
        # 只有用户明确表达了"记住/保存"意图才提取
        if not (DURABLE_MEMORY_INTENT_PATTERN.search(user_text) or DURABLE_MEMORY_INTENT_ZH_PATTERN.search(user_text)):
            return [], []

        promotions = []
        rejections = []
        for line in str(final_answer or "").splitlines():
            text = line.strip()
            if not text or REDACTED_VALUE in text:
                continue
            for topic, pattern in DURABLE_MEMORY_LINE_PATTERNS:
                match = pattern.match(text)
                if not match:
                    continue
                note_text = match.group(1).strip()
                if note_text:
                    reason = self.reject_durable_reason(note_text)
                    if reason:
                        rejections.append(f"{topic}:{reason}")
                        break
                    promotions.append((topic, note_text))
                break
        return promotions, rejections

    def promote_durable_memory(self, user_message, final_answer):
        """从 final_answer 提取长期记忆并写入 memory。"""
        promotions, rejections = self.extract_durable_promotions(user_message, final_answer)
        promoted, superseded = self.memory.promote_durable(promotions)
        self.session["memory"] = self.memory.to_dict()
        self.last_durable_promotions = promoted
        self.last_durable_rejections = rejections
        self.last_durable_superseded = superseded
        return promoted, rejections, superseded

    # === ask：主循环 ===

    def ask(self, user_message):
        """执行一次完整的 agent 回合，直到产出最终答案或命中停止条件。

        这是整个 runtime 的总调度器。

        流程（主循环）：
        1. 组 prompt（_build_prompt_and_metadata）
        2. 发给模型（model_client.complete）
        3. 解析输出（parse）
        4. 如果是工具调用 -> 执行工具（run_tool） -> 回到步骤1
        5. 如果是最终答案 -> 返回

        停止条件：
        - 模型返回了 final answer
        - 达到 max_steps 工具调用上限
        - 达到 max_attempts 尝试上限（模型一直返回无效格式）
        """
        run_started_at = time.monotonic()

        # 记录用户消息
        self.memory.set_task_summary(user_message)
        self.record({"role": "user", "content": user_message, "created_at": now()})

        # 创建任务状态和运行记录
        task_state = TaskState.create(run_id=self.new_run_id(), task_id=self.new_task_id(), user_request=user_message)
        task_state.resume_status = self.resume_state.get("status", CHECKPOINT_NONE_STATUS)
        self.current_task_state = task_state
        self.current_run_dir = self.run_store.start_run(task_state)

        self.emit_trace(task_state, "run_started", {
            "task_id": task_state.task_id,
            "user_request": clip(user_message, 300),
        })

        tool_steps = 0
        attempts = 0
        # max_attempts 允许比 max_steps 更多（因为模型可能返回无效格式需要重试）
        max_attempts = max(self.max_steps * 3, self.max_steps + 4)

        # ===================== 主循环 =====================
        while tool_steps < self.max_steps and attempts < max_attempts:
            attempts += 1
            task_state.record_attempt()
            self.run_store.write_task_state(task_state)

            # --- 步骤1：构建 prompt ---
            prompt_started_at = time.monotonic()
            # 构建提示词
            """
            内部调用 context_manager.build() 的过程中，有一套完整的裁剪机制：
            
            
            """
            prompt, prompt_metadata = self._build_prompt_and_metadata(user_message)


            self.emit_trace(task_state, "prompt_built", {
                "prompt_metadata": prompt_metadata,
                "duration_ms": int((time.monotonic() - prompt_started_at) * 1000),
            })

            # 检查 checkpoint 状态，必要时创建 checkpoint
            if prompt_metadata.get("resume_status") == CHECKPOINT_PARTIAL_STALE_STATUS:
                checkpoint = self.create_checkpoint(task_state, user_message, trigger="freshness_mismatch")
                self.run_store.write_task_state(task_state)
                self.emit_trace(task_state, "checkpoint_created", {
                    "checkpoint_id": checkpoint["checkpoint_id"],
                    "trigger": "freshness_mismatch",
                })
            elif prompt_metadata.get("resume_status") == CHECKPOINT_WORKSPACE_MISMATCH_STATUS:
                self.emit_trace(task_state, "runtime_identity_mismatch", {
                    "fields": list(prompt_metadata.get("runtime_identity_mismatch_fields", [])),
                })
                checkpoint = self.create_checkpoint(task_state, user_message, trigger="workspace_mismatch")
                self.run_store.write_task_state(task_state)
                self.emit_trace(task_state, "checkpoint_created", {
                    "checkpoint_id": checkpoint["checkpoint_id"],
                    "trigger": "workspace_mismatch",
                })
            if prompt_metadata.get("budget_reductions"):
                checkpoint = self.create_checkpoint(task_state, user_message, trigger="context_reduction")
                self.run_store.write_task_state(task_state)
                self.emit_trace(task_state, "checkpoint_created", {
                    "checkpoint_id": checkpoint["checkpoint_id"],
                    "trigger": "context_reduction",
                })

            self.emit_trace(task_state, "model_requested", {
                "attempts": task_state.attempts,
                "tool_steps": task_state.tool_steps,
                "prompt_cache_key": prompt_metadata.get("prompt_cache_key"),
            })

            # --- 步骤2：调用模型 ---
            prompt_cache_key = None
            prompt_cache_retention = None
            if getattr(self.model_client, "supports_prompt_cache", False):
                prompt_cache_key = prompt_metadata.get("prompt_cache_key")
                prompt_cache_retention = "in_memory"

            model_started_at = time.monotonic()
            raw = self.model_client.complete(
                prompt,
                self.max_new_tokens,
                prompt_cache_key=prompt_cache_key,
                prompt_cache_retention=prompt_cache_retention,
            )
            completion_metadata = dict(getattr(self.model_client, "last_completion_metadata", {}) or {})
            if completion_metadata:
                prompt_metadata.update(completion_metadata)
            self.last_completion_metadata = completion_metadata
            self.last_prompt_metadata = prompt_metadata

            # --- 步骤3：解析输出 ---
            kind, payload = self.parse(raw)
            self.emit_trace(task_state, "model_parsed", {
                "kind": kind,
                "completion_metadata": completion_metadata,
                "duration_ms": int((time.monotonic() - model_started_at) * 1000),
            })

            # --- 步骤4：处理工具调用 ---
            if kind == "tool":
                tool_steps += 1
                name = payload.get("name", "")
                args = payload.get("args", {})
                task_state.record_tool(name)

                tool_started_at = time.monotonic()
                result = self.run_tool(name, args)

                # 记录工具结果到 history
                self.record({
                    "role": "tool",
                    "name": name,
                    "args": args,
                    "content": result,
                    "created_at": now(),
                })
                self.run_store.write_task_state(task_state)
                self.emit_trace(task_state, "tool_executed", {
                    "name": name,
                    "args": args,
                    "result": clip(result, 500),
                    "duration_ms": int((time.monotonic() - tool_started_at) * 1000),
                    **dict(self._last_tool_result_metadata or {}),
                })

                # 创建 checkpoint（用于可能的恢复）
                checkpoint = self.create_checkpoint(task_state, user_message, trigger="tool_executed")
                self.run_store.write_task_state(task_state)
                self.emit_trace(task_state, "checkpoint_created", {
                    "checkpoint_id": checkpoint["checkpoint_id"],
                    "trigger": "tool_executed",
                })

                # 继续下一轮循环
                continue

            # --- 处理重试请求（模型返回格式错误）---
            if kind == "retry":
                self.record({"role": "assistant", "content": payload, "created_at": now()})
                self.run_store.write_task_state(task_state)
                continue

            # --- 步骤5：处理最终答案 ---
            final = (payload or raw).strip()
            self.record({"role": "assistant", "content": final, "created_at": now()})
            task_state.finish_success(final)
            self.promote_durable_memory(user_message, final)

            checkpoint = self.create_checkpoint(task_state, user_message, trigger="run_finished")
            self.run_store.write_task_state(task_state)
            self.emit_trace(task_state, "checkpoint_created", {
                "checkpoint_id": checkpoint["checkpoint_id"],
                "trigger": "run_finished",
            })
            self.emit_trace(task_state, "run_finished", {
                "status": task_state.status,
                "stop_reason": task_state.stop_reason,
                "final_answer": final,
                "run_duration_ms": int((time.monotonic() - run_started_at) * 1000),
            })

            # 写最终报告
            self.run_store.write_report(task_state, self.redact_artifact(self.build_report(task_state)))
            return final

        # ===================== 达到停止条件 =====================
        if attempts >= max_attempts and tool_steps < self.max_steps:
            final = "Stopped after too many malformed model responses without a valid tool call or final answer."
            task_state.stop_retry_limit(final)
        else:
            final = "Stopped after reaching the step limit without a final answer."
            task_state.stop_step_limit(final)

        self.record({"role": "assistant", "content": final, "created_at": now()})
        self.promote_durable_memory(user_message, final)
        self.run_store.write_task_state(task_state)

        checkpoint = self.create_checkpoint(task_state, user_message, trigger=task_state.stop_reason or "run_stopped")
        self.emit_trace(task_state, "checkpoint_created", {
            "checkpoint_id": checkpoint["checkpoint_id"],
            "trigger": task_state.stop_reason or "run_stopped",
        })
        self.emit_trace(task_state, "run_finished", {
            "status": task_state.status,
            "stop_reason": task_state.stop_reason,
            "final_answer": final,
            "run_duration_ms": int((time.monotonic() - run_started_at) * 1000),
        })
        self.run_store.write_report(task_state, self.redact_artifact(self.build_report(task_state)))
        return final

    # === run_tool：工具执行 ===

    def run_tool(self, name, args):
        """执行一次工具调用，带完整护栏。

        流水线：
        1. 工具是否存在
        2. 参数是否合法
        3. 是否重复调用（防止死循环）
        4. 是否需要审批（危险操作）
        5. 执行工具
        6. 更新记忆

        所有危险操作（写文件、执行命令）都需要审批。
        """
        # 1. 工具是否存在
        tool = self.tools.get(name)
        if tool is None:
            self._last_tool_result_metadata = {
                "tool_status": "rejected",
                "tool_error_code": "unknown_tool",
                "security_event_type": "",
                "risk_level": "high",
                "read_only": False,
                "affected_paths": [],
                "workspace_changed": False,
                "diff_summary": [],
            }
            return f"error: unknown tool '{name}'"

        # 2. 参数是否合法
        try:
            self.validate_tool(name, args)
        except Exception as exc:
            example = self.tool_example(name)
            message = f"error: invalid arguments for {name}: {exc}"
            if example:
                message += f"\nexample: {example}"
            security_event_type = "path_escape" if "path escapes workspace" in str(exc) else ""
            self._last_tool_result_metadata = {
                "tool_status": "rejected",
                "tool_error_code": "invalid_arguments",
                "security_event_type": security_event_type,
                "risk_level": "high" if tool["risky"] else "low",
                "read_only": not tool["risky"],
                "affected_paths": [],
                "workspace_changed": False,
                "diff_summary": [],
            }
            return message

        # 3. 是否重复调用（防止死循环）
        if self.repeated_tool_call(name, args):
            self._last_tool_result_metadata = {
                "tool_status": "rejected",
                "tool_error_code": "repeated_identical_call",
                "security_event_type": "",
                "risk_level": "high" if tool["risky"] else "low",
                "read_only": not tool["risky"],
                "affected_paths": [],
                "workspace_changed": False,
                "diff_summary": [],
            }
            return f"error: repeated identical tool call for {name}; choose a different tool or return a final answer"

        # 4. 是否需要审批
        if tool["risky"] and not self.approve(name, args):
            self._last_tool_result_metadata = {
                "tool_status": "rejected",
                "tool_error_code": "approval_denied",
                "security_event_type": "read_only_block" if self.read_only else "approval_denied",
                "risk_level": "high",
                "read_only": False,
                "affected_paths": [],
                "workspace_changed": False,
                "diff_summary": [],
            }
            return f"error: approval denied for {name}"

        # 5. 执行前快照（危险操作）
        before_snapshot = self.capture_workspace_snapshot() if tool["risky"] else {}
        after_snapshot = before_snapshot

        try:
            result = clip(tool["run"](args))
            # 6. 执行后快照
            after_snapshot = self.capture_workspace_snapshot() if tool["risky"] else before_snapshot
            affected_paths, diff_summary = self.diff_workspace_snapshots(before_snapshot, after_snapshot)
            workspace_changed = bool(affected_paths)

            tool_status = "ok"
            tool_error_code = ""

            # shell 命令：根据 exit_code 判断是否成功
            if name == "run_shell":
                match = re.search(r"exit_code:\s*(-?\d+)", result)
                exit_code = int(match.group(1)) if match else 0
                if exit_code != 0 and workspace_changed:
                    tool_status = "partial_success"
                    tool_error_code = "tool_partial_success"
                elif exit_code != 0:
                    tool_status = "error"
                    tool_error_code = "tool_failed"

            # 7. 更新记忆
            self.update_memory_after_tool(name, args, result)

            self._last_tool_result_metadata = {
                "tool_status": tool_status,
                "tool_error_code": tool_error_code,
                "security_event_type": "",
                "risk_level": "high" if tool["risky"] else "low",
                "read_only": not tool["risky"],
                "affected_paths": affected_paths,
                "workspace_changed": workspace_changed,
                "workspace_fingerprint": self.workspace.fingerprint(),
                "diff_summary": diff_summary,
            }
            self.record_process_note_for_tool(name, self._last_tool_result_metadata)
            return result

        except Exception as exc:
            after_snapshot = self.capture_workspace_snapshot() if tool["risky"] else before_snapshot
            affected_paths, diff_summary = self.diff_workspace_snapshots(before_snapshot, after_snapshot)
            workspace_changed = bool(affected_paths)
            security_event_type = "path_escape" if "path escapes workspace" in str(exc) else ""
            self._last_tool_result_metadata = {
                "tool_status": "partial_success" if workspace_changed else "error",
                "tool_error_code": "tool_partial_success" if workspace_changed else "tool_failed",
                "security_event_type": security_event_type,
                "risk_level": "high" if tool["risky"] else "low",
                "read_only": not tool["risky"],
                "affected_paths": affected_paths,
                "workspace_changed": workspace_changed,
                "workspace_fingerprint": self.workspace.fingerprint(),
                "diff_summary": diff_summary,
            }
            self.record_process_note_for_tool(name, self._last_tool_result_metadata)
            return f"error: tool {name} failed: {exc}"

    def repeated_tool_call(self, name, args):
        """检查是否是重复的工具调用（同一工具 + 同样参数，连续出现两次）。

        防止 agent 在没有新信息时死循环。
        """
        tool_events = [item for item in self.session["history"] if item["role"] == "tool"]
        if len(tool_events) < 2:
            return False
        recent = tool_events[-2:]
        return all(item["name"] == name and item["args"] == args for item in recent)

    @staticmethod
    def new_task_id():
        """生成新的 task ID。"""
        return "task_" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]

    @staticmethod
    def new_run_id():
        """生成新的 run ID。"""
        return "run_" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]

    def build_report(self, task_state):
        """构建最终报告：一次运行的摘要和指标。"""
        return {
            "run_id": task_state.run_id,
            "task_id": task_state.task_id,
            "status": task_state.status,
            "stop_reason": task_state.stop_reason,
            "final_answer": task_state.final_answer,
            "tool_steps": task_state.tool_steps,
            "attempts": task_state.attempts,
            "checkpoint_id": task_state.checkpoint_id,
            "resume_status": task_state.resume_status,
            "task_state": task_state.to_dict(),
            "prompt_metadata": self.last_prompt_metadata,
            "durable_promotions": list(self.last_durable_promotions),
            "durable_rejections": list(self.last_durable_rejections),
            "durable_superseded": list(self.last_durable_superseded),
            "redacted_env": self.detected_secret_env_summary(),
        }

    def tool_example(self, name):
        """获取工具的使用示例。"""
        return toolkit.tool_example(name)

    def validate_tool(self, name, args):
        """校验工具参数合法性。"""
        toolkit.validate_tool(self, name, args)
        # delegate 有额外深度检查
        if name == "delegate":
            if self.depth >= self.max_depth:
                raise ValueError("delegate depth exceeded")

    # === 工具方法（转发到 toolkit） ===

    def tool_list_files(self, args):
        return toolkit.tool_list_files(self, args)

    def tool_read_file(self, args):
        return toolkit.tool_read_file(self, args)

    def tool_search(self, args):
        return toolkit.tool_search(self, args)

    def tool_run_shell(self, args):
        return toolkit.tool_run_shell(self, args)

    def tool_write_file(self, args):
        return toolkit.tool_write_file(self, args)

    def tool_patch_file(self, args):
        return toolkit.tool_patch_file(self, args)

    def tool_delegate(self, args):
        return toolkit.tool_delegate(self, args)

    # === 审批逻辑 ===

    def approve(self, name, args):
        """根据 approval_policy 决定是否审批通过。

        - read_only: 直接拒绝
        - never: 直接拒绝
        - auto: 直接通过
        - ask: 询问用户（input）
        """
        if self.read_only:
            return False
        if self.approval_policy == "auto":
            return True
        if self.approval_policy == "never":
            return False
        try:
            answer = input(f"approve {name} {json.dumps(args, ensure_ascii=True)}? [y/N] ")
        except EOFError:
            return False
        return answer.strip().lower() in {"y", "yes"}

    # === 模型输出解析 ===

    @staticmethod
    def parse(raw):
        """把模型原始输出解析成结构化决策。

        支持的格式：
        1. <tool>{JSON}</tool> - JSON 风格工具调用
        2. <tool name="xxx">...</tool> - XML 风格工具调用
        3. <final>...</final> - 最终答案
        4. 纯文本 - 也当作 final answer

        返回：(kind, payload)
        - kind = "tool" / "final" / "retry"
        - payload = 工具参数dict 或 答案字符串
        """
        raw = str(raw)

        # 情况1：<tool>JSON</tool>
        if "<tool>" in raw and ("<final>" not in raw or raw.find("<tool>") < raw.find("<final>")):
            body = Pico.extract(raw, "tool")
            try:
                payload = json.loads(body)
            except Exception:
                return "retry", Pico.retry_notice("model returned malformed tool JSON")
            if not isinstance(payload, dict):
                return "retry", Pico.retry_notice("tool payload must be a JSON object")
            if not str(payload.get("name", "")).strip():
                return "retry", Pico.retry_notice("tool payload is missing a tool name")
            args = payload.get("args", {})
            if args is None:
                payload["args"] = {}
            elif not isinstance(args, dict):
                return "retry", Pico.retry_notice()
            return "tool", payload

        # 情况2：<tool name="xxx">...</tool>
        if "<tool" in raw and ("<final>" not in raw or raw.find("<tool") < raw.find("<final>")):
            payload = Pico.parse_xml_tool(raw)
            if payload is not None:
                return "tool", payload
            return "retry", Pico.retry_notice()

        # 情况3：<final>答案</final>
        if "<final>" in raw:
            final = Pico.extract(raw, "final").strip()
            if final:
                return "final", final
            return "retry", Pico.retry_notice("model returned an empty <final> answer")

        # 情况4：纯文本
        raw = raw.strip()
        if raw:
            return "final", raw
        return "retry", Pico.retry_notice("model returned an empty response")

    @staticmethod
    def retry_notice(problem=None):
        """生成重试提示，告诉模型正确格式。"""
        prefix = "Runtime notice"
        if problem:
            prefix += f": {problem}"
        else:
            prefix += ": model returned malformed tool output"
        return (
            f"{prefix}. Reply with a valid <tool> call or a non-empty <final> answer. "
            'For multi-line files, prefer <tool name="write_file" path="file.py"><content>...</content></tool>.'
        )

    @staticmethod
    def parse_xml_tool(raw):
        """解析 XML 风格的工具调用。"""
        match = re.search(r"<tool(?P<attrs>[^>]*)>(?P<body>.*?)</tool>", raw, re.S)
        if not match:
            return None
        attrs = Pico.parse_attrs(match.group("attrs"))
        name = str(attrs.pop("name", "")).strip()
        if not name:
            return None

        body = match.group("body")
        args = dict(attrs)
        # 提取标签内容
        for key in ("content", "old_text", "new_text", "command", "task", "pattern", "path"):
            if f"<{key}>" in body:
                args[key] = Pico.extract_raw(body, key)

        body_text = body.strip("\n")
        if name == "write_file" and "content" not in args and body_text:
            args["content"] = body_text
        if name == "delegate" and "task" not in args and body_text:
            args["task"] = body_text.strip()
        return {"name": name, "args": args}

    @staticmethod
    def parse_attrs(text):
        """解析 XML 属性字符串（如 name="xxx" path='yyy'）。"""
        attrs = {}
        for match in re.finditer(r"""([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:"([^"]*)"|'([^']*)')""", text):
            attrs[match.group(1)] = match.group(2) if match.group(2) is not None else match.group(3)
        return attrs

    @staticmethod
    def extract(text, tag):
        """提取 <tag>...</tag> 之间的内容。"""
        start_tag = f"<{tag}>"
        end_tag = f"</{tag}>"
        start = text.find(start_tag)
        if start == -1:
            return text
        start += len(start_tag)
        end = text.find(end_tag, start)
        if end == -1:
            return text[start:].strip()
        return text[start:end].strip()

    @staticmethod
    def extract_raw(text, tag):
        """提取 <tag>...</tag> 之间的原始内容（不去首尾空白）。"""
        start_tag = f"<{tag}>"
        end_tag = f"</{tag}>"
        start = text.find(start_tag)
        if start == -1:
            return text
        start += len(start_tag)
        end = text.find(end_tag, start)
        if end == -1:
            return text[start:]
        return text[start:end]

    # === 复位和路径处理 ===

    def reset(self):
        """重置会话：清空 history 和 memory。"""
        self.session["history"] = []
        self.session["memory"].clear()
        self.session["memory"].update(memorylib.default_memory_state())
        self.memory = memorylib.LayeredMemory(self.session["memory"], workspace_root=self.root)
        self.session_store.save(self.session)

    def path(self, raw_path):
        """解析路径，确保不超出 workspace root（防止 ../ 逃逸）。"""
        path = Path(raw_path)
        path = path if path.is_absolute() else self.root / path
        resolved = path.resolve()
        if os.path.commonpath([str(self.root), str(resolved)]) != str(self.root):
            raise ValueError(f"path escapes workspace: {raw_path}")
        return resolved


# MiniAgent 是 Pico 的别名（历史兼容）
MiniAgent = Pico
