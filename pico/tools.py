"""工具定义与执行辅助逻辑。

可以把这个文件看成 agent 的能力白名单：模型能申请哪些动作、这些动作
如何做参数校验，以及最终如何执行，都是在这里定义的。
"""

# 标准库
import shutil      # 用于检查命令是否存在（which）
import subprocess  # 用于执行 shell 命令
import textwrap    # 用于格式化输出
from functools import partial  # 偏函数绑定：将 agent 实例绑定到工具函数

# 项目内部模块
from .workspace import IGNORED_PATH_NAMES, clip  # IGNORED_PATH_NAMES: 忽略的目录/文件名；clip: 截断长文本


# ============================================================================
# 工具规格定义（Tool Specifications）
# ============================================================================
# 每个工具在此声明自己的：
#   - schema: 参数规范（参数名=类型=默认值）
#   - risky: 是否危险操作（危险操作需要 user 审批）
#   - description: 工具的人类可读描述
#
# 注意：这里只定义"工具能做什么"，实际执行逻辑在下面的 _TOOL_RUNNERS 中。

# 基本工具
BASE_TOOL_SPECS = {
    # list_files: 列出目录内容
    "list_files": {
        "schema": {"path": "str='.'"},       # path: 目录路径，默认为当前目录
        "risky": False,                       # 读取操作，无风险
        "description": "List files in the workspace.",
    },
    # read_file: 按行范围读取文件
    "read_file": {
        "schema": {"path": "str", "start": "int=1", "end": "int=200"},
        # path: 文件路径（必填）；start: 起始行（默认1）；end: 结束行（默认200）
        "risky": False,
        "description": "Read a UTF-8 file by line range.",
    },
    # search: 搜索文件内容
    "search": {
        "schema": {"pattern": "str", "path": "str='.'"},
        # pattern: 搜索关键词（必填）；path: 搜索路径（默认当前目录）
        "risky": False,
        "description": "Search the workspace with rg or a simple fallback.",
        # 优先使用 ripgrep（rg），如果没有则降级为 Python 朴素搜索
    },
    # run_shell: 执行 shell 命令----这里需要权限申请，要不然危险，Shell 命令是用户与操作系统内核进行交互的文本指令
    "run_shell": {
        "schema": {"command": "str", "timeout": "int=20"},
        # command: 要执行的命令（必填）；timeout: 超时秒数（默认20，上限120）
        "risky": True,                        # 危险操作：可执行任意命令
        "description": "Run a shell command in the repo root.",#允许 Agent 在系统环境中运行 Shell 命令
    },
    # write_file: 写入文本文件
    "write_file": {
        "schema": {"path": "str", "content": "str"},
        # path: 文件路径（必填）；content: 文件内容（必填）
        "risky": True,                        # 危险操作：创建/覆盖文件
        "description": "Write a text file.",
    },
    # patch_file: 替换文件中精确的一块文本
    "patch_file": {
        "schema": {"path": "str", "old_text": "str", "new_text": "str"},
        # path: 文件路径（必填）；old_text: 要替换的原文（必填）；new_text: 替换后的文本（必填）
        "risky": True,                        # 危险操作：修改现有文件
        "description": "Replace one exact text block in a file.",
    },
}

# delegate 工具的规格：用于让子 agent 调查某个任务
DELEGATE_TOOL_SPEC = {
    "schema": {"task": "str", "max_steps": "int=3"},
    # task: 调查任务描述（必填）；max_steps: 子 agent 最大步数（默认3） 这意味着子智能体最多只能进行 3 次操作（比如读 3 个文件，或者搜 2 次关键词）
    "risky": False,
    "description": "Ask a bounded read-only child agent to investigate.",
    # 子 agent 是只读的，只能调查，不能写文件或执行危险命令
}


# ============================================================================
# 工具使用示例（Tool Examples）
# ============================================================================
# 每个工具的 XML 输出示例，供模型学习正确格式
# Few-Shot 样式 让模型学习，返回正确的json 格式
TOOL_EXAMPLES = {
    "list_files": '<tool>{"name":"list_files","args":{"path":"."}}</tool>',
    "read_file": '<tool>{"name":"read_file","args":{"path":"README.md","start":1,"end":80}}</tool>',
    "search": '<tool>{"name":"search","args":{"pattern":"binary_search","path":"."}}</tool>',
    "run_shell": '<tool>{"name":"run_shell","args":{"command":"uv run --with pytest python -m pytest -q","timeout":20}}</tool>',
    # write_file 和 patch_file 使用 XML 风格，便于多行内容转义
    "write_file": '<tool name="write_file" path="binary_search.py"><content>def binary_search(nums, target):\n    return -1\n</content></tool>',
    "patch_file": '<tool name="patch_file" path="binary_search.py"><old_text>return -1</old_text><new_text>return mid</new_text></tool>',
    "delegate": '<tool>{"name":"delegate","args":{"task":"inspect README.md","max_steps":3}}</tool>',
}


# ============================================================================
# 工具注册表构建
# ============================================================================

def build_tool_registry(agent):
    """
    构建 agent 的完整工具注册表。

    流程：
    1. 遍历 BASE_TOOL_SPECS 中的每个工具
    2. 将工具的执行函数（_TOOL_RUNNERS）与 agent 实例绑定（通过 partial）
    3. 将 delegate 工具（有条件地）加入注册表

    参数：
        agent: Pico/Runtime 实例，包含 depth、max_depth 等嵌套深度信息

    返回：
        dict: {工具名: {schema, risky, description, run}}
        其中 run 是绑定好 agent 的偏函数，调用时只需传 (args)
    """
    # 第1步：用 partial 将每个工具函数与 agent 实例绑定
    # _TOOL_RUNNERS 中的函数签名是 (agent, args)，经过 partial 后变成 (args)
    tools = {
        name: {**spec, "run": partial(_TOOL_RUNNERS[name], agent)}
        for name, spec in BASE_TOOL_SPECS.items()
    }

    # 第2步：有条件地注册 delegate 工具
    # 只有当 agent.depth < agent.max_depth 时，delegate 才可用
    # 原因：当深度耗尽时，再创建子 agent 没有意义，反而增加开销
    if agent.depth < agent.max_depth:
        tools["delegate"] = {**DELEGATE_TOOL_SPEC, "run": partial(tool_delegate, agent)}
    return tools


# ============================================================================
# 工具使用示例查询
# ============================================================================

def tool_example(name):
    """返回指定工具的使用示例字符串。"""
    return TOOL_EXAMPLES.get(name, "")


# ============================================================================
# 工具参数校验
# ============================================================================

def validate_tool(agent, name, args):
    """
    在执行工具之前校验参数是否合法。

    校验原则：
    - 必填参数是否存在
    - 参数类型是否正确
    - 参数值是否在允许范围内
    - 路径是否在 workspace 内（由 agent.path() 保证）

    参数校验失败时抛出 ValueError，runtime 会捕获并返回错误信息给模型。

    参数：
        agent: Pico/Runtime 实例
        name: 工具名
        args: 模型传来的参数字典

    异常：
        ValueError: 参数校验失败
    """
    args = args or {}  # 容错：args 可能为 None

    # ---- list_files 校验 ----
    if name == "list_files":
        # 第1步：将相对路径解析为绝对路径（同时检查是否逃逸 workspace）
        path = agent.path(args.get("path", "."))
        # 第2步：校验 path 必须是目录
        if not path.is_dir():
            raise ValueError("path is not a directory")
        return

    # ---- read_file 校验 ----
    if name == "read_file":
        # 第1步：解析并校验文件路径
        path = agent.path(args["path"])
        if not path.is_file():
            raise ValueError("path is not a file")
        # 第2步：校验行号范围（start >= 1, end >= start）
        start = int(args.get("start", 1))
        end = int(args.get("end", 200))
        if start < 1 or end < start:
            raise ValueError("invalid line range")
        return

    # ---- search 校验 ----
    if name == "search":
        # 第1步：搜索关键词不能为空
        pattern = str(args.get("pattern", "")).strip()
        if not pattern:
            raise ValueError("pattern must not be empty")
        # 第2步：校验搜索路径合法（在 workspace 内）
        agent.path(args.get("path", "."))
        return

    # ---- run_shell 校验 ----
    if name == "run_shell":
        # 第1步：命令不能为空
        command = str(args.get("command", "")).strip()
        if not command:
            raise ValueError("command must not be empty")
        # 第2步：超时时间范围 [1, 120] 秒
        timeout = int(args.get("timeout", 20))
        if timeout < 1 or timeout > 120:
            raise ValueError("timeout must be in [1, 120]")
        return

    # ---- write_file 校验 ----
    if name == "write_file":
        # 第1步：解析路径
        path = agent.path(args["path"])
        # 第2步：不能是目录
        if path.exists() and path.is_dir():
            raise ValueError("path is a directory")
        # 第3步：content 参数必须存在
        if "content" not in args:
            raise ValueError("missing content")
        return

    # ---- patch_file 校验 ----
    if name == "patch_file":
        # 第1步：路径必须是已存在的文件
        path = agent.path(args["path"])
        if not path.is_file():
            raise ValueError("path is not a file")
        # 第2步：old_text 不能为空
        old_text = str(args.get("old_text", ""))
        if not old_text:
            raise ValueError("old_text must not be empty")
        # 第3步：new_text 参数必须存在
        if "new_text" not in args:
            raise ValueError("missing new_text")
        # 第4步：old_text 在文件中必须恰好出现一次（精确替换，避免歧义）
        text = path.read_text(encoding="utf-8")
        count = text.count(old_text)
        if count != 1:
            raise ValueError(f"old_text must occur exactly once, found {count}")
        return

    # ---- delegate 校验 ----
    if name == "delegate":
        # 任务描述不能为空
        task = str(args.get("task", "")).strip()
        if not task:
            raise ValueError("task must not be empty")
        return


# ============================================================================
# 工具执行函数（Tool Runners）
# ============================================================================
# 每个工具的实际执行逻辑，签名统一为 (agent, args) -> str
# 返回值是字符串，会被写回模型的 context（作为 tool result）

def tool_list_files(agent, args):
    """
    列出目录中的文件/子目录。

    流程：
    1. 解析目标路径
    2. 过滤忽略列表中的条目（.git、__pycache__ 等）
    3. 排序：目录优先，然后按文件名排序
    4. 截断至前 200 条
    5. 格式化为 [D]（目录）或 [F]（文件）前缀输出

    参数：
        agent: Pico 实例
        args: {"path": "可选，默认为 '.'"}

    返回：
        str: 格式化的目录列表，每行如 "[D] src" 或 "[F] README.md"
    """
    # 第1步：解析路径（同时检查是否逃逸 workspace）
    path = agent.path(args.get("path", "."))
    if not path.is_dir():
        raise ValueError("path is not a directory")

    # 第2步：遍历目录，过滤忽略的文件/目录
    entries = [
        item for item in sorted(path.iterdir(), key=lambda item: (item.is_file(), item.name.lower()))
        # 排序逻辑：目录(is_file=False)排在前，文件排在后，再按文件名排序
        if item.name not in IGNORED_PATH_NAMES  # 过滤 .git、__pycache__、node_modules 等
    ]

    # 第3步：格式化输出
    lines = []
    for entry in entries[:200]:  # 最多显示 200 条，防止过长
        kind = "[D]" if entry.is_dir() else "[F]"
        lines.append(f"{kind} {entry.relative_to(agent.root)}")  # 显示相对路径
    return "\n".join(lines) or "(empty)"


def tool_read_file(agent, args):
    """
    按行范围读取文件内容。

    流程：
    1. 解析并校验文件路径
    2. 解析行号范围
    3. 读取文件并切片
    4. 格式化为带行号输出（每行前加行号和冒号）

    参数：
        agent: Pico 实例
        args: {"path": "文件路径", "start": "起始行（默认1）", "end": "结束行（默认200）"}

    返回：
        str: 格式如 "# README.md\\n   1: 第一行内容\\n   2: 第二行内容"
    """
    # 第1步：解析文件路径
    path = agent.path(args["path"])
    if not path.is_file():
        raise ValueError("path is not a file")

    # 第2步：解析行号范围
    start = int(args.get("start", 1))
    end = int(args.get("end", 200))
    if start < 1 or end < start:
        raise ValueError("invalid line range")

    # 第3步：读取文件（errors="replace" 防止编码错误导致整个读取失败）
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()

    # 第4步：切片并格式化（带行号，右对齐4位）
    body = "\n".join(f"{number:>4}: {line}" for number, line in enumerate(lines[start - 1:end], start=start))

    # 第5步：加文件头（相对路径）
    return f"# {path.relative_to(agent.root)}\n{body}"


def tool_search(agent, args):
    """
    在工作区中搜索包含关键词的文件行。

    搜索策略：
    - 优先使用 ripgrep（rg）：快速、支持正则、智能大小写
    - 如果没有 rg，降级为 Python 朴素字符串搜索（对大仓库很慢）

    流程：
    1. 解析搜索路径和关键词
    2. 检查 rg 是否可用
    3a. 用 rg 搜索：返回匹配行的文件路径:行号:内容
    3b. 用 Python 搜索：遍历文件，逐行匹配
    4. 限制最多返回 200 条结果

    参数：
        agent: Pico 实例
        args: {"pattern": "搜索关键词", "path": "搜索路径（默认.）"}

    返回：
        str: 每行格式 "filepath:linenumber:content"，无匹配时返回 "(no matches)"
    """
    # 第1步：获取搜索条件
    pattern = str(args.get("pattern", "")).strip()
    if not pattern:
        raise ValueError("pattern must not be empty")
    path = agent.path(args.get("path", "."))

    # 第2步：检查 ripgrep 是否可用
    if shutil.which("rg"):
        # --- 路径A：使用 ripgrep（高效） ---
        # rg -n: 显示行号；--smart-case: 大写时精确匹配，小写时忽略大小写
        # --max-count 200: 限制结果数量
        result = subprocess.run(
            ["rg", "-n", "--smart-case", "--max-count", "200", pattern, str(path)],
            cwd=agent.root,                  # 在仓库根目录执行
            capture_output=True,             # 捕获 stdout 和 stderr
            text=True,                        # 返回字符串而非字节
        )
        # 返回匹配内容或错误信息
        return result.stdout.strip() or result.stderr.strip() or "(no matches)"

    # --- 路径B：降级为 Python 朴素搜索（无 rg 时） ---
    matches = []

    # 第3步：收集要搜索的文件列表
    if path.is_file():
        # 如果目标是文件，直接搜索该文件
        files = [path]
    else:
        # 如果是目录，递归收集所有文件（排除忽略列表）
        files = [
            item for item in path.rglob("*")
            if item.is_file()
            and not any(part in IGNORED_PATH_NAMES for part in item.relative_to(agent.root).parts)
        ]

    # 第4步：逐文件逐行搜索
    for file_path in files:
        for number, line in enumerate(file_path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            if pattern.lower() in line.lower():  # 大小写不敏感
                matches.append(f"{file_path.relative_to(agent.root)}:{number}:{line}")
                if len(matches) >= 200:  # 达到上限就停止
                    return "\n".join(matches)

    return "\n".join(matches) or "(no matches)"


def tool_run_shell(agent, args):
    """
    在仓库根目录执行一条 shell 命令。

    安全措施：
    - cwd 固定在仓库根目录，防止 cd 到其他位置
    - 使用 agent.shell_env() 过滤环境变量，防止敏感信息泄露
    - 超时限制，防止挂起
    - 返回 exit_code + stdout + stderr，模型可据此判断成功或失败

    流程：
    1. 解析命令和超时
    2. 调用 subprocess.run 执行
    3. 格式化输出（exit_code、stdout、stderr）

    参数：
        agent: Pico 实例
        args: {"command": "shell命令", "timeout": "超时秒数（默认20）"}

    返回：
        str: 格式化的执行结果，包含 exit_code、stdout、stderr
    """
    # 第1步：解析命令
    command = str(args.get("command", "")).strip()
    if not command:
        raise ValueError("command must not be empty")

    # 第2步：解析超时
    timeout = int(args.get("timeout", 20))
    if timeout < 1 or timeout > 120:
        raise ValueError("timeout must be in [1, 120]")

    # 第3步：执行命令
    # shell=True: Windows/Linux 兼容性，允许管道等 shell 特性
    # env: 使用过滤后的环境变量（移除敏感变量）
    result = subprocess.run(
        command,
        cwd=agent.root,           # 固定在仓库根目录执行
        shell=True,
        capture_output=True,
        text=True,
        timeout=timeout,          # 超时保护
        env=agent.shell_env(),    # 过滤后的环境变量
    )

    # 第4步：格式化输出
    return textwrap.dedent(
        f"""\
        exit_code: {result.returncode}
        stdout:
        {result.stdout.strip() or "(empty)"}
        stderr:
        {result.stderr.strip() or "(empty)"}
        """
    ).strip()


def tool_write_file(agent, args):
    """
    创建或覆盖写入一个文本文件。

    流程：
    1. 解析目标路径
    2. 确保父目录存在（mkdir -p）
    3. 写入内容
    4. 返回写入信息

    参数：
        agent: Pico 实例
        args: {"path": "文件路径", "content": "文件内容"}

    返回：
        str: 如 "wrote src/main.py (1024 chars)"
    """
    # 第1步：解析路径
    path = agent.path(args["path"])
    content = str(args["content"])

    # 第2步：确保父目录存在（类似 mkdir -p）
    path.parent.mkdir(parents=True, exist_ok=True)

    # 第3步：写入文件
    path.write_text(content, encoding="utf-8")

    # 第4步：返回写入结果
    return f"wrote {path.relative_to(agent.root)} ({len(content)} chars)"


def tool_patch_file(agent, args):
    """
    精确替换文件中的一块文本（old_text -> new_text）。

    约束：
    - old_text 必须在文件中恰好出现一次（精确匹配）
    - 替换是原子性的（一次性 replace，不支持多出出现的情况）
    - 这样设计是为了让 patch 行为确定、可解释

    流程：
    1. 解析路径，校验是文件
    2. 校验 old_text 非空且恰好出现一次
    3. 读取文件，执行 replace（只替换第一个）
    4. 写回文件

    参数：
        agent: Pico 实例
        args: {"path": "文件路径", "old_text": "要替换的原文", "new_text": "替换后的文本"}

    返回：
        str: 如 "patched src/main.py"
    """
    # 第1步：解析路径
    path = agent.path(args["path"])
    if not path.is_file():
        raise ValueError("path is not a file")

    # 第2步：校验 old_text
    old_text = str(args.get("old_text", ""))
    if not old_text:
        raise ValueError("old_text must not be empty")
    if "new_text" not in args:
        raise ValueError("missing new_text")

    # 第3步：读取并校验 old_text 出现次数
    text = path.read_text(encoding="utf-8")
    count = text.count(old_text)
    if count != 1:
        raise ValueError(f"old_text must occur exactly once, found {count}")

    # 第4步：执行替换（count=1 表示只替换第一个，防止意外替换多处）
    path.write_text(text.replace(old_text, str(args["new_text"]), 1), encoding="utf-8")

    return f"patched {path.relative_to(agent.root)}"


def tool_delegate(agent, args):
    """
    创建一个只读的子 agent 来"调查"某个任务。

    设计原则：
    - 子 agent 是受限的调查员，不是执行者
    - 只读模式（read_only=True）禁止写文件、执行 shell
    - max_steps 受限（默认3），防止无限递归
    - 子 agent 的结论以文本形式返回给父 agent

    流程：
    1. 检查嵌套深度未超限
    2. 构造子 Pico 实例（只读、受限）
    3. 将父 agent 的上下文（历史、记忆）注入子 agent
    4. 执行子 agent 的 ask()
    5. 返回调查结果

    参数：
        agent: Pico 实例（父 agent）
        args: {"task": "调查任务描述", "max_steps": "最大步数（默认3）"}

    返回：
        str: "delegate_result:\\n" + 子 agent 的最终答案
    """
    # 第1步：检查嵌套深度  # 超过后不在暴露
    #超过深度后，delegate 工具调用直接返回错误，模型收到错误后需要自己想办法（重试或换策略），不会真的创建子 agent。
    if agent.depth >= agent.max_depth:
        raise ValueError("delegate depth exceeded")

    # 第2步：获取任务描述
    task = str(args.get("task", "")).strip()
    if not task:
        raise ValueError("task must not be empty")

    # 第3步：构造子 Pico 实例
    from .runtime import Pico

    child = Pico(
        model_client=agent.model_client,       # 复用父的模型客户端
        workspace=agent.workspace,             # 共享同一个工作区
        session_store=agent.session_store,       # 共享会话存储 代表可以读取主agent的全部记忆
        run_store=agent.run_store,               # 共享运行记录存储
        approval_policy="never",                 # 永远不需要审批（只读）
        max_steps=int(args.get("max_steps", 3)),  # 受限步数
        max_new_tokens=agent.max_new_tokens,    # 复用父的 token 上限
        depth=agent.depth + 1,                   # 深度 +1
        max_depth=agent.max_depth,               # 最大深度不变
        read_only=True,                          # 强制只读
        secret_env_names=agent.secret_env_names,  # 继承敏感信息配置
        shell_env_allowlist=agent.shell_env_allowlist,
    )

    # 第4步：注入父 agent 的上下文
    # 将父 agent 的对话历史（最近300字符）作为背景注入子 agent
    child.session["memory"]["task"] = task  #把 task 写入 自己 memory["task"] 后
    child.session["memory"]["notes"] = [clip(agent.history_text(), 300)]

    # 第5步：执行子 agent 并返回结果
    return "delegate_result:\n" + child.ask(task)


# ============================================================================
# 工具运行函数映射表
# ============================================================================
# 将工具名映射到对应的执行函数
# 注意：这里只包含基础工具（不需要特殊处理的）
# delegate 工具在 build_tool_registry 中单独处理（有条件地注册）

_TOOL_RUNNERS = {
    "list_files": tool_list_files,
    "read_file": tool_read_file,
    "search": tool_search,
    "run_shell": tool_run_shell,
    "write_file": tool_write_file,
    "patch_file": tool_patch_file,
}
