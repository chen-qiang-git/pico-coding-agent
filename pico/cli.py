"""命令行入口。

这个模块负责把"用户怎么启动 pico"翻译成 runtime 能理解的对象：
解析参数、挑模型后端、构建工作区快照、恢复或新建 session，
最后进入 one-shot 或交互式循环。
"""

# 解析命令行参数
import argparse
# 操作系统相关：读取环境变量、操作路径
import os
# 终端大小获取、字符串处理
import shutil
# Python 运行时：退出码、stdin/stdout
import sys
# 文本缩进格式化
import textwrap

# 从 models.py 导入三种模型客户端
from .models import AnthropicCompatibleModelClient, OllamaModelClient, OpenAICompatibleModelClient
# 从 runtime.py 导入 Pico（主 agent）和 SessionStore（会话存储）
from .runtime import Pico, SessionStore
# 从 workspace.py 导入 WorkspaceContext（工作区上下文）和 middle（文本居中工具）
from .workspace import WorkspaceContext, middle

# 默认视为 secret 的环境变量名（会在 trace/report 中被脱敏）
DEFAULT_SECRET_ENV_NAMES = (
    "OPENAI_API_KEY",
    "OPENAI_API_TOKEN",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "RIGHT_CODES_API_KEY",
    "GITHUB_PAT",
    "GH_PAT",
)

# 启动界面的 ASCII 艺术（一只猫）
WELCOME_ART = (
    "        /\\___/\\",
    "       (  o o  )",
    "       /   ^   \\",
    "      /|       |\\",
)
WELCOME_NAME = "pico"                              # agent 名字
WELCOME_SUBTITLE = "local coding agent"           # 副标题
WELCOME_STATUS = "calm shell, ready for work"     # 状态信息
# 内置命令的帮助文本（格式化缩进）
HELP_DETAILS = textwrap.dedent(
    """\
    Commands:
    /help    Show this help message.
    /memory  Show the agent's distilled working memory.
    /session Show the path to the saved session file.
    /reset   Clear the current session history and memory.
    /exit    Exit the agent.
    """
).strip()


# 各 provider 的默认值
DEFAULT_OLLAMA_MODEL = "qwen3.5:4b"                       # Ollama 默认模型
DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"          # Ollama 服务地址
DEFAULT_OPENAI_MODEL = "deepseek-v4"                    # 默认模型
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"   # OpenAI 官方端点
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-4-6"            # Anthropic 默认模型
DEFAULT_ANTHROPIC_BASE_URL = "https://www.right.codes/claude/v1"  # Anthropic 兼容端点
LEGACY_SECRET_ENV_NAMES_VAR = "MINI_CODING_AGENT_SECRET_ENV_NAMES"  # 旧版环境变量名（兼容）
SECRET_ENV_NAMES_VAR = "PICO_SECRET_ENV_NAMES"          # 新版环境变量名

# 根据模型名自动识别 base_url（模型名包含哪个 key 就用对应 URL）
MODEL_BASE_URL_MAP = {
    "deepseek": "https://api.deepseek.com",
    "qwen": "https://dashscope.aliyuncs.com/api/v1",
    "doubao": "https://ark.cn-beijing.volces.com/api/v3",
    "spark": "https://spark-api.xf-yun.com/v3.1",
    "ernie": "https://aip.baidubce.com/rpc/2.0/ai_custom/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com/v1",
}

# 不同模型的 API 路径（注意：/v1 前缀已在 base_url 中，这里只接路径部分）
MODEL_API_PATH_MAP = {
    "deepseek": "/chat/completions",
    "qwen": "/services/aigc/text-generation/text_generation",
    "doubao": "/api/v3",
    "spark": "/v3.1/chat",
    "ernie": "/wenxinworkshop/chat",
    "gemini": "/models",
    "openai": "/responses",
    "anthropic": "/messages",
}


def _auto_api_path(model):
    """根据模型名自动推断 API 路径。"""
    if not model:
        return "/v1/responses"
    model_lower = model.lower()
    for key, path in MODEL_API_PATH_MAP.items():
        if key in model_lower:
            return path
    return "/v1/responses"


def _auto_base_url(model):
    """根据模型名自动推断 base_url（不含路径）。"""
    if not model:
        return None
    model_lower = model.lower()
    for key, url in MODEL_BASE_URL_MAP.items():
        if key in model_lower:
            return url
    return None


def _effective_model(args, provider):
    """决定使用哪个模型。

    优先级：
    1. 用户通过 --model 显式指定
    2. 对应 provider 的环境变量（如 OPENAI_MODEL）
    3. 代码里的默认值
    """
    # 显式指定的模型名优先
    explicit_model = getattr(args, "model", None)
    if explicit_model:
        return explicit_model
    # 其次查环境变量
    if provider == "openai":
        model = os.environ.get("OPENAI_MODEL")
        if model:
            return model
        return DEFAULT_OPENAI_MODEL
    if provider == "anthropic":
        model = os.environ.get("ANTHROPIC_MODEL")
        if model:
            return model
        return DEFAULT_ANTHROPIC_MODEL
    # 默认用 Ollama
    return DEFAULT_OLLAMA_MODEL


def _first_env(*names):
    """返回第一个存在且非空的环境变量值，都不存在则返回空字符串。"""
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return ""


def _configured_secret_names(args):
    """收集所有需要脱敏的环境变量名。

    来源：默认名单 + 用户通过 --secret-env-name 指定的 + 环境变量 PICO_SECRET_ENV_NAMES。
    """
    # 从默认名单开始
    configured_secret_names = set(DEFAULT_SECRET_ENV_NAMES)
    # 加上用户命令行指定的（转大写）
    configured_secret_names.update(str(name).upper() for name in args.secret_env_names)
    # 加上环境变量里配置的（新版或旧版兼容）
    extra_names = os.environ.get(SECRET_ENV_NAMES_VAR, "")
    if not extra_names.strip():
        extra_names = os.environ.get(LEGACY_SECRET_ENV_NAMES_VAR, "")
    if extra_names.strip():
        configured_secret_names.update(
            item.strip().upper()
            for item in extra_names.split(",")
            if item.strip()
        )
    return sorted(configured_secret_names)


def _build_model_client(args):
    """根据 --provider 参数构造对应的模型客户端。

    CLI 只负责选择用哪个 client，真正的提示词格式、HTTP 协议等都封装在 models.py。
    """
    provider = getattr(args, "provider", "openai")
    if provider == "openai":
        # OpenAI 兼容接口（GPT 等）
        model = _effective_model(args, provider)
        base_url = getattr(args, "base_url", None) or _auto_base_url(model) or os.environ.get("OPENAI_API_BASE") or DEFAULT_OPENAI_BASE_URL
        # os.environ.get  系统读取我们设置的key
        api_key = os.environ.get("OPENAI_API_KEY", "")
        return OpenAICompatibleModelClient(
            model=model,
            base_url=base_url,
            api_key=api_key,
            temperature=args.temperature,
            timeout=getattr(args, "openai_timeout", getattr(args, "ollama_timeout", 300)),
            api_path=_auto_api_path(model),
        )
    if provider == "anthropic":
        # Anthropic 兼容接口（Claude 等），key 兼容多个环境变量
        model = _effective_model(args, provider)
        base_url = getattr(args, "base_url", None) or _auto_base_url(model) or os.environ.get("ANTHROPIC_API_BASE") or DEFAULT_ANTHROPIC_BASE_URL
        api_key = _first_env("ANTHROPIC_API_KEY", "RIGHT_CODES_API_KEY", "OPENAI_API_KEY")
        return AnthropicCompatibleModelClient(
            model=model,
            base_url=base_url,
            api_key=api_key,
            temperature=args.temperature,
            timeout=getattr(args, "openai_timeout", getattr(args, "ollama_timeout", 300)),
        )
    # 默认走 Ollama
    model = _effective_model(args, provider)
    host = getattr(args, "host", DEFAULT_OLLAMA_HOST)
    return OllamaModelClient(
        model=model,
        host=host,
        temperature=args.temperature,
        top_p=args.top_p,
        timeout=args.ollama_timeout,
    )


def build_welcome(agent, model, host):
    """生成启动欢迎界面。

    根据终端宽度动态调整 ASCII 艺术和信息面板的布局。
    """
    # 获取终端宽度（最小 68，最大 84）
    width = max(68, min(shutil.get_terminal_size((80, 20)).columns, 84))
    inner = width - 4      # 内容区宽度（去掉边框）
    gap = 3                # 左信息和右信息之间的空格
    left_width = (inner - gap) // 2       # 左列宽度
    right_width = inner - gap - left_width  # 右列宽度

    def row(text):
        """单行信息（全宽）"""
        body = middle(text, width - 4)
        return f"| {body.ljust(width - 4)} |"

    def divider(char="-"):
        """分隔线"""
        return "+" + char * (width - 2) + "+"

    def center(text):
        """居中行"""
        body = middle(text, inner)
        return f"| {body.center(inner)} |"

    def cell(label, value, size):
        """标签-值单元格（固定宽度）"""
        body = middle(f"{label:<9} {value}", size)
        return body.ljust(size)

    def pair(left_label, left_value, right_label, right_value):
        """左右两个单元格组成一行"""
        left = cell(left_label, left_value, left_width)
        right = cell(right_label, right_value, right_width)
        return f"| {left}{' ' * gap}{right} |"

    line = divider("=")
    rows = [center(text) for text in WELCOME_ART]  # ASCII 艺术
    rows.extend(
        [
            center(WELCOME_NAME),          # "pico"
            center(WELCOME_SUBTITLE),      # "local coding agent"
            center(WELCOME_STATUS),       # "calm shell, ready for work"
            divider("-"),
            row(""),
            row("WORKSPACE  " + middle(agent.workspace.cwd, inner - 11)),  # 当前目录
            pair("MODEL", model, "BRANCH", agent.workspace.branch),        # 模型 & Git 分支
            pair("APPROVAL", agent.approval_policy, "SESSION", agent.session["id"]),  # 审批模式 & 会话ID
            row(""),
        ]
    )
    return "\n".join([line, *rows, line])


def build_agent(args):
    """根据 CLI 参数装配出一个可运行的 Pico 实例。

    命令行参数只是字符串和开关，runtime 需要的是已经装配好的对象：
    model client、workspace snapshot、session store、secret 配置等。
    这个函数负责把"启动参数"翻译成"agent 运行现场"。

    输入：argparse 解析后的 args
    输出：一个 Pico 实例（新建或从旧 session 恢复）
    """
    # 1. 收集需要脱敏的环境变量名
    configured_secret_names = _configured_secret_names(args)
    # 2. 在指定目录下建立工作区快照（.pico/ 等）
    workspace = WorkspaceContext.build(args.cwd)
    # 3. Session 持久化目录
    store = SessionStore(workspace.repo_root + "/.pico/sessions")
    # 4. 构造模型客户端
    model = _build_model_client(args)
    # 5. 判断是恢复旧 session 还是新建
    session_id = args.resume
    if session_id == "latest":
        session_id = store.latest()  # 找到最新的 session
    if session_id:
        # 恢复旧 session：从磁盘加载历史继续工作
        return Pico.from_session(
            model_client=model,
            workspace=workspace,
            session_store=store,
            session_id=session_id,
            approval_policy=args.approval,
            max_steps=args.max_steps,
            max_new_tokens=args.max_new_tokens,
            secret_env_names=configured_secret_names,
        )
    # 新建 session
    return Pico(
        model_client=model,
        workspace=workspace,
        session_store=store,
        approval_policy=args.approval,
        max_steps=args.max_steps,
        max_new_tokens=args.max_new_tokens,
        secret_env_names=configured_secret_names,
    )


def build_arg_parser():
    """构建命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Minimal coding agent for Ollama, OpenAI-compatible, or Anthropic-compatible models.",
    )
    # 位置参数：可选的一次性提示词（不传则进入交互模式）
    parser.add_argument("prompt", nargs="*", help="Optional one-shot prompt.")
    # 工作目录
    parser.add_argument("--cwd", default=".", help="Workspace directory.")
    # 模型后端选择
    parser.add_argument("--provider", choices=("ollama", "openai", "anthropic"), default="openai", help="Model backend to use.")
    # 模型名覆盖
    parser.add_argument(
        "--model",
        default=None,
        help="Model name override. Defaults to qwen3.5:4b for Ollama, OPENAI_MODEL for openai, and ANTHROPIC_MODEL for anthropic when set.",
    )
    # Ollama 服务地址
    parser.add_argument("--host", default=DEFAULT_OLLAMA_HOST, help="Ollama server URL.")
    # OpenAI/Anthropic 兼容接口的 base URL
    parser.add_argument("--base-url", default=None, help="Provider API base URL for openai or anthropic.")
    # Ollama 请求超时（秒）
    parser.add_argument("--ollama-timeout", type=int, default=300, help="Ollama request timeout in seconds.")
    # OpenAI 兼容请求超时（秒）
    parser.add_argument("--openai-timeout", type=int, default=300, help="OpenAI-compatible request timeout in seconds.")
    # 恢复的 session ID，或 "latest"
    parser.add_argument("--resume", default=None, help="Session id to resume or 'latest'.")
    # 危险操作（写文件、执行命令）的审批模式
    parser.add_argument("--approval", choices=("ask", "auto", "never"), default="ask", help="Approval policy for risky tools.")
    # 额外视为 secret 的环境变量名
    parser.add_argument(
        "--secret-env-name",
        dest="secret_env_names",
        action="append",
        default=[],
        help="Extra environment variable names to treat as secrets for trace/report redaction.",
    )
    # 单次任务最大工具调用轮数
    parser.add_argument("--max-steps", type=int, default=6, help="Maximum tool/model iterations per request.")
    # 单次模型输出最大 token 数
    parser.add_argument("--max-new-tokens", type=int, default=512, help="Maximum model output tokens per step.")
    # 采样温度（Ollama 用）
    parser.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature sent to Ollama.")
    # Top-p 采样（Ollama 用）
    parser.add_argument("--top-p", type=float, default=0.9, help="Top-p sampling value sent to Ollama.")
    return parser


def main(argv=None):
    """主入口：解析参数 -> 装配 agent -> 根据是否有 prompt 决定 one-shot 或 REPL 模式。"""
    # 1. 解析命令行参数
    args = build_arg_parser().parse_args(argv)
    # 2. 装配出可用的 Pico agent
    agent = build_agent(args)

    # 从 agent 里取出 model 和 host 用于显示欢迎界面
    model = getattr(agent.model_client, "model", getattr(args, "model", DEFAULT_OLLAMA_MODEL))
    host = getattr(agent.model_client, "host", getattr(agent.model_client, "base_url", getattr(args, "host", DEFAULT_OLLAMA_HOST)))
    # 3. 打印欢迎界面
    print(build_welcome(agent, model=model, host=host))

    if args.prompt:
        # === one-shot 模式：只跑一次 ask，不进入 REPL ===
        prompt = " ".join(args.prompt).strip()
        if prompt:
            print()
            try:
                print(agent.ask(prompt))
            except RuntimeError as exc:
                print(str(exc), file=sys.stderr)
                return 1
        return 0

    # === 交互式 REPL 模式 ===
    while True:
        try:
            user_input = input("\npico> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("")
            return 0

        if not user_input:
            continue
        if user_input in {"/exit", "/quit"}:
            return 0
        if user_input == "/help":
            print(HELP_DETAILS)
            continue
        if user_input == "/memory":
            print(agent.memory_text())       # 打印 agent 提炼的工作记忆
            continue
        if user_input == "/session":
            print(agent.session_path)        # 打印 session 保存路径
            continue
        if user_input == "/reset":
            agent.reset()                    # 重置会话历史和记忆
            print("session reset")
            continue

        print()
        try:
            print(agent.ask(user_input))
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
