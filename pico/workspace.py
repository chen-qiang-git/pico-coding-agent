"""工作区快照工具。

这个模块负责在 agent 按需读文件之前，先给它一份便宜的"仓库第一印象"。
这份快照刻意保持小而稳定：主要包含 Git 事实和少量白名单项目文档。
"""

# 执行外部命令（git），用于获取仓库信息
import subprocess
# 文本格式化缩进
import textwrap
# SHA256 哈希，用于生成仓库指纹
import hashlib
# JSON 序列化
import json
# UTC 时间，用于生成 ISO 格式时间戳
from datetime import datetime, timezone
# 跨平台路径操作
from pathlib import Path

MAX_TOOL_OUTPUT = 4000        # 单次工具输出的最大字符数（超出截断）
MAX_HISTORY = 12000          # 历史记录最大字符数（目前未使用）
# 白名单文件：只预加载这些文档，不会扫描整个仓库
DOC_NAMES = ("AGENTS.md", "README.md", "pyproject.toml", "package.json")
# 扫描时忽略的目录名（Git 缓存、虚拟环境、IDE 配置等）
IGNORED_PATH_NAMES = {".git", ".pico", "__pycache__", ".pytest_cache", ".ruff_cache", ".venv", "venv"}


def now():
    """返回当前 UTC 时间的 ISO 格式字符串。"""
    return datetime.now(timezone.utc).isoformat()


def clip(text, limit=MAX_TOOL_OUTPUT):
    """如果文本超过 limit 字符，则截断并在末尾加提示。

    作用：防止工具输出过长，塞满 prompt 或 token 限额。
    """
    text = str(text)
    if len(text) <= limit:
        return text
    # 截断并说明被砍掉了多少字符
    return text[:limit] + f"\n...[truncated {len(text) - limit} chars]"


def middle(text, limit):
    """如果文本超过 limit，从中间截断（保留头尾）。

    作用：比如超长的文件路径，取中间一部分 + ... + 末尾。
    """
    text = str(text).replace("\n", " ")  # 换行符替换成空格（适合单行展示）
    if len(text) <= limit:
        return text
    if limit <= 3:
        return text[:limit]               # limit 太小直接砍
    # 两端各留一半，中间用 ... 连接
    left = (limit - 3) // 2
    right = limit - 3 - left
    return text[:left] + "..." + text[-right:]


class WorkspaceContext:
    """工作区快照：保存仓库的关键信息，供 agent 理解"自己在哪工作"。

    这个快照在 agent 启动时生成，之后基本不变（除非显式重建）。
    只包含 Git 事实和白名单文档，不会扫描整个仓库。
    """

    def __init__(self, cwd, repo_root, branch, default_branch, status, recent_commits, project_docs):
        """初始化工作区快照。

        参数：
            cwd           当前工作目录（启动 pico 时的目录）
            repo_root     Git 仓库根目录（.git 所在的目录）
            branch        当前 Git 分支名
            default_branch 默认分支（通常是 main 或 master）
            status        git status --short 的输出（简化后的仓库状态）
            recent_commits 最近 5 条 commit（用于了解最近项目变化）
            project_docs  白名单文档内容（README、pyproject.toml 等）
        """
        self.cwd = cwd
        self.repo_root = repo_root
        self.branch = branch
        self.default_branch = default_branch
        self.status = status
        self.recent_commits = recent_commits
        self.project_docs = project_docs

    @classmethod
    def build(cls, cwd, repo_root_override=None):
        """构建并返回一个新的 WorkspaceContext 实例。

        这是工厂方法，agent 启动时调用一次。
        内部通过执行 git 命令获取各种仓库信息。

        参数：
            cwd              启动时传入的工作目录（可以是子目录）
            repo_root_override 手动指定 repo_root（一般不传，自动从 git 获取）
        """
        # 把路径转成绝对路径
        cwd = Path(cwd).resolve()

        def git(args, fallback=""):
            """执行一条 git 命令，返回 stdout，失败时返回 fallback。

            内部嵌套函数：方便在同一 cwd 下多次调用 git。
            所有 git 操作共用同一个 5 秒超时，防止卡死。
            """
            try:
                result = subprocess.run(
                    ["git", *args],        # git 子命令（拆成列表，subprocess 自动处理）
                    cwd=cwd,               # 在 cwd 目录下执行
                    capture_output=True,    # 捕获 stdout 和 stderr
                    text=True,             # 返回字符串而不是字节
                    check=True,            # 非零退出码会抛异常
                    timeout=5,             # 最多等 5 秒
                )
                # strip() 去首尾空白，如果结果为空则用 fallback
                return result.stdout.strip() or fallback
            except Exception:
                # 超时、git 不存在、不是仓库、任何错误 → 返回 fallback
                return fallback

        # 确定仓库根目录
        # 如果手动指定了 repo_root_override就用它，否则执行 git rev-parse --show-toplevel 自动找
        repo_root = (
            Path(repo_root_override).resolve()
            if repo_root_override is not None
            else Path(git(["rev-parse", "--show-toplevel"], str(cwd))).resolve()
        )

        # 收集白名单文档
        docs = {}
        # 同时扫描 repo_root 和 cwd，这样在子目录启动时也能看到本地文档；
        # 用相对路径做 key，避免同一份文档被重复收集。
        for base in (repo_root, cwd):
            for name in DOC_NAMES:
                path = base / name
                if not path.exists():
                    continue
                # 相对路径作为 key（避免重复）
                key = str(path.relative_to(repo_root))
                if key in docs:
                    continue
                # 文档内容截断到 1200 字符
                docs[key] = clip(path.read_text(encoding="utf-8", errors="replace"), 1200)

        # 构建并返回实例
        return cls(
            cwd=str(cwd),
            repo_root=str(repo_root),
            branch=git(["branch", "--show-current"], "-") or "-",       # 当前分支名
            # 默认分支：去掉 origin/ 前缀（如果有的话）
            default_branch=(
                lambda branch: branch[len("origin/") :] if branch.startswith("origin/") else branch
            )(git(["symbolic-ref", "--short", "refs/remotes/origin/HEAD"], "origin/main") or "origin/main"),
            status=clip(git(["status", "--short"], "clean") or "clean", 1500),  # 仓库状态（截断到 1500）
            recent_commits=[line for line in git(["log", "--oneline", "-5"]).splitlines() if line],  # 最近 5 条 commit
            project_docs=docs,
        )

    def text(self):
        """生成一段供 LLM 阅读的文本描述（会被放进 prompt prefix）。

        格式：
        Workspace:
        - cwd: ...
        - repo_root: ...
        - branch: ...
        - default_branch: ...
        - status: ...
        - recent_commits: ...
        - project_docs: ...
        """
        commits = "\n".join(f"- {line}" for line in self.recent_commits) or "- none"
        docs = "\n".join(f"- {path}\n{snippet}" for path, snippet in self.project_docs.items()) or "- none"
        return textwrap.dedent(
            f"""\
            Workspace:
            - cwd: {self.cwd}
            - repo_root: {self.repo_root}
            - branch: {self.branch}
            - default_branch: {self.default_branch}
            - status:
            {self.status}
            - recent_commits:
            {commits}
            - project_docs:
            {docs}
            """
        ).strip()

    def fingerprint(self):
        """生成仓库状态的"指纹"（SHA256 哈希值）。

        用途：判断仓库是否发生了足够大的变化，
        从而决定是否需要丢弃缓存中的 prompt prefix，重新构建。
        """
        # 把所有关键字段打包成 dict（排序 key 保证顺序一致）
        payload = {
            "cwd": self.cwd,
            "repo_root": self.repo_root,
            "branch": self.branch,
            "default_branch": self.default_branch,
            "status": self.status,
            "recent_commits": list(self.recent_commits),
            "project_docs": dict(self.project_docs),
        }
        # JSON 序列化成字符串 → SHA256 哈希 → 十六进制字符串
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
