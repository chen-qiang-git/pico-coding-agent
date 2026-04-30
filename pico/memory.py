"""多步 agent 运行时使用的轻量工作记忆。

session history 负责保存完整事件流；这个模块只保存更小的一层工作集：
当前任务摘要、最近接触的文件、文件短摘要，以及少量跨轮笔记。
这样下一轮 prompt 还能接上上一轮，但不会被整段历史塞满。
"""

# hashlib: 计算文件 SHA256 哈希，用于检测文件内容是否发生变化（freshness）
import hashlib
from datetime import datetime
# re: 解析 MEMORY.md 索引格式、提取 topic slug、从笔记文本中匹配主语
import re
from pathlib import Path

from .workspace import clip, now

# ========== 容量上限常量 ==========
WORKING_FILE_LIMIT = 8      # working.recent_files 最多存 8 个文件路径
EPISODIC_NOTE_LIMIT = 12   # episodic_notes 最多存 12 条情景笔记
FILE_SUMMARY_LIMIT = 6     # 渲染给模型时最多展示 6 个文件摘要

# 持久化主题的元数据模板：topic slug -> 标题 / 摘要 / 标签
"""
.epico/memory/
  MEMORY.md                    ← 索引
  topics/
    project-conventions.md     ← 项目规范
    key-decisions.md           ← 关键决策
    dependency-facts.md        ← 依赖事实
    user-preferences.md        ← 用户偏好
"""
# 定义了 4 个长期记忆主题：项目规范、关键决策、依赖事实、用户偏好
DURABLE_TOPIC_DEFAULTS = {
    "project-conventions": {
        "title": "Project Conventions",
        "summary": "Stable repository conventions.",
        "tags": ["convention"],
    },
    "key-decisions": {
        "title": "Key Decisions",
        "summary": "Long-lived decisions and rationale anchors.",
        "tags": ["decision"],
    },
    "dependency-facts": {
        "title": "Dependency Facts",
        "summary": "Stable dependency and environment facts.",
        "tags": ["dependency"],
    },
    "user-preferences": {
        "title": "User Preferences",
        "summary": "Stable user preferences.",
        "tags": ["preference"],
    },
}


# ========== 默认记忆状态结构 ==========
# 返回一个小而结构化的状态，而不是一大段自由文本。
# 结构分三层：working（工作记忆）、episodic_notes（情景笔记）、file_summaries（文件摘要）
def default_memory_state():
    return {
        "working": {
            "task_summary": "",   # 当前任务的一行摘要，供下一轮 prompt 使用
            "recent_files": [],   # 最近访问过的文件路径列表（按访问顺序，最新在末尾）
        },
        "episodic_notes": [],    # 情景笔记列表（临时，跨轮使用，session 结束则消失）
        "file_summaries": {},    # path -> {summary, created_at, freshness}，文件内容短摘要
        "task": "",              # = working.task_summary 的副本，兼容旧格式
        "files": [],             # = working.recent_files 的副本，兼容旧格式
        "notes": [],             # = [note["text"] for note in episodic_notes] 的副本
        "next_note_index": 0,    # 分配给下一条新笔记的递增序号，防止笔记序号重复
    }


# ========== 持久化记忆存储（ Durable Memory Store ）============
# 原理：workspace/.pico/memory/ 目录下存储记忆，格式为 Markdown 文件
#       MEMORY.md 作为索引，topics/*.md 存储各主题的笔记
#       笔记按 topic 分组，只有被显式提升（promote）的笔记才会写入磁盘
class DurableMemoryStore:
    def __init__(self, root):
        # root = workspace/.pico/memory/
        self.root = Path(root)
        self.index_path = self.root / "MEMORY.md"    # 索引文件，记录所有 topic 入口
        self.topics_dir = self.root / "topics"        # 主题笔记目录，每个 topic 一个 .md 文件

    # 返回所有 topic slug 列表（从索引文件读取）
    def topic_slugs(self):
        return [topic["topic"] for topic in self.load_index()]

    # 解析 MEMORY.md 索引文件，提取所有 topic 条目及其元数据
    # MEMORY.md 格式示例:
    #   - [project-conventions](topics/project-conventions.md): Project Conventions
    #     - summary: Stable repository conventions.
    #     - tags: convention
    def load_index(self):
        if not self.index_path.exists():
            return []
        lines = self.index_path.read_text(encoding="utf-8").splitlines()
        topics = []
        current = None
        for raw in lines:
            line = raw.strip()
            # 匹配: - [topic-slug](topics/topic.md): Title
            match = re.match(r"- \[([^\]]+)\]\([^)]+\):\s*(.+)", line)
            if match:
                current = {
                    "topic": match.group(1).strip(),   # topic slug，如 "project-conventions"
                    "title": match.group(2).strip(),   # 显示标题，如 "Project Conventions"
                    "summary": "",
                    "tags": [],
                }
                topics.append(current)
                continue
            if current is None:
                continue
            # 匹配: - summary: xxx
            summary_match = re.match(r"- summary:\s*(.+)", line)
            if summary_match:
                current["summary"] = summary_match.group(1).strip()
                continue
            # 匹配: - tags: tag1, tag2
            tags_match = re.match(r"- tags:\s*(.+)", line)
            if tags_match:
                current["tags"] = [tag.strip() for tag in tags_match.group(1).split(",") if tag.strip()]
        return topics

    # 加载某个 topic 下的所有笔记
    # topics/{topic}.md 结构:
    #   # Project Conventions
    #   - topic: project-conventions
    #   - summary: Stable repository conventions.
    #   - tags: convention
    #   - updated_at: 2026-04-26T10:00:00
    #
    #   ## Notes
    #   - 这里的每行就是一条笔记文本
    def load_topic_notes(self, topic):
        path = self.topics_dir / f"{topic}.md"
        if not path.exists():
            return []
        lines = path.read_text(encoding="utf-8").splitlines()
        notes = []
        capture = False    # 是否正在捕获 ## Notes 后的内容
        updated_at = ""
        tags = []
        for raw in lines:
            line = raw.strip()
            if line.startswith("- tags:"):
                tags = [tag.strip() for tag in line.split(":", 1)[1].split(",") if tag.strip()]
            elif line.startswith("- updated_at:"):
                updated_at = line.split(":", 1)[1].strip()
            elif line == "## Notes":
                capture = True                  # 开始捕获笔记行
            elif capture and line.startswith("- "):
                notes.append(
                    {
                        "text": line[2:].strip(),  # 去掉 "- " 前缀得到笔记正文
                        "tags": tags,
                        "source": topic,
                        "created_at": updated_at or now(),
                        "kind": "durable",          # 标记为持久化笔记，区别于情景笔记
                    }
                )
        return notes

    # 从笔记文本中提取"主语"，用于判断新旧笔记是否冲突需要替换
    # 例如: "package.json specifies node_version=18" -> "package.json"
    #       "API_BASE should be set to https://api.example.com" -> "API_BASE"
    #       "Python 用于数据分析" -> "Python"（中文支持）
    # 匹配模式：X is Y / X are Y / X use(s) Y / X should Y / X是Y / X使用Y
    @staticmethod
    def _subject_key(text):
        text = str(text).strip()
        patterns = (
            r"^(.+?)\s+is\s+.+$",         # "X is Y"
            r"^(.+?)\s+are\s+.+$",         # "X are Y"
            r"^(.+?)\s+uses?\s+.+$",       # "X use Y" / "X uses Y"
            r"^(.+?)\s+should\s+.+$",      # "X should Y"
            r"^(.+?)是.+$",                # 中文 "X是Y"
            r"^(.+?)使用.+$",              # 中文 "X使用Y"
        )
        for pattern in patterns:
            match = re.match(pattern, text, re.I)
            if match:
                subject = " ".join(_tokenize(match.group(1)))
                return subject or None
        return None

    # 根据 query 关键词，从持久化记忆中查找最相关的笔记
    # 排序规则：精确标签命中(1分) > 关键词重叠数 > 新旧程度（时间戳）
    # 不使用 embedding，仅基于词集合匹配
    def retrieval_candidates(self, query, limit=3):
        query_tokens = _tokenize(query)       # query 的词集合
        ranked = []
        for topic in self.load_index():
            notes = self.load_topic_notes(topic["topic"])
            for note in notes:
                note_tags = {tag.lower() for tag in note.get("tags", [])}
                # note_tokens = 笔记正文词 + topic标题词 + 标签词（合并集合）
                note_tokens = _tokenize(note.get("text", "")) | _tokenize(topic.get("title", "")) | note_tags
                exact_tag_match = int(bool(query_tokens & note_tags))  # 标签精确命中=1分，否则=0
                keyword_overlap = len(query_tokens & note_tokens)     # 关键词重叠token数
                if exact_tag_match == 0 and keyword_overlap == 0:
                    continue  # 没有任何匹配，跳过
                recency = _parse_timestamp(note.get("created_at"))
                ranked.append(((exact_tag_match, keyword_overlap, recency), note))
        # 按(标签分, 关键词分, 时间戳)降序排列
        ranked.sort(key=lambda item: item[0], reverse=True)
        return [note for _, note in ranked[:limit]]

    # 将 topics 列表写回 MEMORY.md 索引文件
    def _write_index(self, topics):
        self.root.mkdir(parents=True, exist_ok=True)
        self.topics_dir.mkdir(parents=True, exist_ok=True)
        lines = ["# Durable Memory Index", ""]
        for topic in topics:
            lines.append(f"- [{topic['topic']}](topics/{topic['topic']}.md): {topic['title']}")
            lines.append(f"  - summary: {topic['summary']}")
            lines.append(f"  - tags: {', '.join(topic['tags'])}")
        self.index_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")

    # 将某 topic 的笔记列表写回 topics/{topic}.md 文件
    def _write_topic(self, topic, notes):
        self.topics_dir.mkdir(parents=True, exist_ok=True)
        meta = DURABLE_TOPIC_DEFAULTS[topic]  # 获取该 topic 的元数据模板
        lines = [
            f"# {meta['title']}",
            "",
            f"- topic: {topic}",
            f"- summary: {meta['summary']}",
            f"- tags: {', '.join(meta['tags'])}",
            f"- updated_at: {now()}",         # 每次写入都更新 updated_at
            "",
            "## Notes",
        ]
        for note in notes:
            lines.append(f"- {note}")
        (self.topics_dir / f"{topic}.md").write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")

    # 将笔记从情景记忆提升（promote）到持久化记忆
    # promotions = [("topic-slug", "笔记文本"), ...]
    # 核心逻辑：
    #   1. 如果新笔记的主语与旧笔记相同，则替换旧笔记（superseded）
    #   2. 如果是全新主语，则追加新笔记
    #   3. 完全重复的笔记会被跳过
    def promote(self, promotions):
        if not promotions:
            return [], []
        topics = {topic["topic"]: topic for topic in self.load_index()}
        topic_notes = {slug: [note["text"] for note in self.load_topic_notes(slug)] for slug in topics}
        results = []
        superseded = []
        for topic, note_text in promotions:
            meta = DURABLE_TOPIC_DEFAULTS[topic]
            # 确保 topic 存在，不存在则创建
            topics.setdefault(
                topic,
                {
                    "topic": topic,
                    "title": meta["title"],
                    "summary": meta["summary"],
                    "tags": list(meta["tags"]),
                },
            )
            existing = topic_notes.setdefault(topic, [])
            if note_text in existing:
                continue  # 完全重复，跳过
            new_subject = self._subject_key(note_text)
            replaced = False
            if new_subject:
                for index, old_text in enumerate(list(existing)):
                    # 旧笔记主语相同 -> 冲突，替换旧笔记
                    if self._subject_key(old_text) == new_subject:
                        superseded.append(f"{topic}: {old_text} -> {note_text}")
                        existing[index] = note_text
                        replaced = True
                        break
            if not replaced:
                existing.append(note_text)  # 无冲突，追加到末尾
            results.append(f"{topic}: {note_text}")
        self._write_index([topics[slug] for slug in sorted(topics)])
        for topic, notes in topic_notes.items():
            self._write_topic(topic, notes)
        return results, superseded


# ========== 工具函数 ==========

# 统一将各种类型的输入转为 list
# 作用：允许调用方传 str / tuple / set / list，统一按 list 处理
def _ensure_list(value):
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, set):
        return list(value)
    if value in (None, ""):
        return []
    return [value]

# 去重但保持顺序
# 作用：用于 recent_files、tags 等需要保持顺序且不允许重复的场景
def _dedupe_preserve_order(items):
    seen = set()
    result = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        result.append(item)
    return result

# 将 raw_path 解析为绝对路径，并验证是否在 workspace_root 内
# 作用：防止子 agent 访问 workspace 之外的文件（安全边界）
# 返回值：如果路径指向 workspace_root 之外，返回 None
def resolve_workspace_path(raw_path, workspace_root=None):
    path = Path(str(raw_path))
    if workspace_root is None:
        return path

    root = Path(workspace_root).resolve()
    candidate = path if path.is_absolute() else root / path
    resolved = candidate.resolve()
    try:
        resolved.relative_to(root)  # 如果不在 root 下，会抛 ValueError
    except ValueError:
        return None  # 越界，返回 None
    return resolved

# 将路径规范化为相对于 workspace_root 的 POSIX 风格路径
# 作用：跨平台一致性存储（Windows 路径分隔符 \ 转成 /）
def canonicalize_path(raw_path, workspace_root=None):
    resolved = resolve_workspace_path(raw_path, workspace_root)
    if resolved is None:
        return Path(str(raw_path)).as_posix()  # 越界则保留原始路径
    if workspace_root is None:
        return Path(str(raw_path)).as_posix()
    root = Path(workspace_root).resolve()
    return resolved.relative_to(root).as_posix()

# 计算文件的 SHA256 哈希，用于检测文件是否发生变化
# 作用：file_summaries 中存储 freshness=文件哈希，文件变化后旧摘要自动失效
def file_freshness(raw_path, workspace_root=None):
    resolved = resolve_workspace_path(raw_path, workspace_root)
    if resolved is None or not resolved.exists() or not resolved.is_file():
        return None
    return hashlib.sha256(resolved.read_bytes()).hexdigest()

# 将文本分解为字母数字下划线 token 集合（用于关键词匹配）
# 作用：_tokenize("API_KEY should be set") -> {"api", "key", "should", "be", "set"}
# 转为小写后进行集合运算，实现简单的词重叠匹配
def _tokenize(text):
    return {token.lower() for token in re.findall(r"[A-Za-z0-9_]+", str(text))}

# 将 ISO 格式时间字符串解析为 Unix timestamp
# 作用：用于按时间新旧排序笔记（时间戳越大越新）
def _parse_timestamp(value):
    if not value:
        return 0.0
    try:
        return datetime.fromisoformat(str(value)).timestamp()
    except Exception:
        return 0.0


# ========== 笔记规范化 ==========
# 作用：将各种格式的笔记（str / dict / 旧格式）统一成标准 dict 格式
# 参数 index：笔记在列表中的原始序号，用于保持顺序
def _normalize_note(note, index):
    # 输入是纯字符串 -> 转为标准 dict
    if isinstance(note, str):
        text = clip(note.strip(), 500)
        return {
            "text": text,
            "tags": [],
            "source": "",
            "created_at": now(),
            "note_index": index,
            "kind": "episodic",
        }

    # 输入既不是 str 也不是 dict -> 强制转为字符串再处理
    if not isinstance(note, dict):
        text = clip(str(note).strip(), 500)
        return {
            "text": text,
            "tags": [],
            "source": "",
            "created_at": now(),
            "note_index": index,
            "kind": "episodic",
        }

    # 输入是 dict，提取各字段并规范化
    text = clip(str(note.get("text", "")).strip(), 500)
    tags = [str(tag).strip() for tag in _ensure_list(note.get("tags", [])) if str(tag).strip()]
    source = str(note.get("source", "")).strip()
    created_at = str(note.get("created_at", "")).strip() or now()
    note_index = int(note.get("note_index", index))  # 优先用原始序号
    kind = str(note.get("kind", "episodic")).strip() or "episodic"
    return {
        "text": text,
        "tags": _dedupe_preserve_order(tags),  # tags 去重并保持顺序
        "source": source,
        "created_at": created_at,
        "note_index": note_index,
        "kind": kind,
    }


# ========== 记忆状态归一化（核心函数）============
# 作用：把"磁盘里可能长得不太一样的旧状态"统一整理成当前 runtime 可直接使用的结构
# 处理：类型错误修复、超长字段截断、去重、补充缺失字段、兼容旧格式迁移
def normalize_memory_state(state, workspace_root=None):
    if state is None:
        state = default_memory_state()
    elif not isinstance(state, dict):
        raise TypeError("memory state must be a mapping")

    # --- working 层：任务摘要 + 最近文件 ---
    working = state.get("working")
    if not isinstance(working, dict):
        working = {}
    working.setdefault("task_summary", "")
    working.setdefault("recent_files", [])
    # task_summary 最多 300 字符，防止 prompt 过长
    working["task_summary"] = clip(str(working.get("task_summary", "")).strip(), 300)
    # recent_files: 去重、路径规范化、截断到最多 WORKING_FILE_LIMIT=8 个
    working["recent_files"] = _dedupe_preserve_order(
        [
            canonicalize_path(path, workspace_root)
            for path in _ensure_list(working.get("recent_files", []))
            if str(path).strip()
        ]
    )[-WORKING_FILE_LIMIT:]
    state["working"] = working

    # 兼容旧格式：如果 task_summary 为空但 state.task 有值，从 task 字段填充
    if not str(working["task_summary"]).strip() and state.get("task"):
        working["task_summary"] = clip(str(state.get("task", "")).strip(), 300)
    # 兼容旧格式：如果 recent_files 为空但 state.files 有值，从 files 字段填充
    if not working["recent_files"] and state.get("files"):
        working["recent_files"] = _dedupe_preserve_order(
            [
                canonicalize_path(path, workspace_root)
                for path in _ensure_list(state.get("files", []))
                if str(path).strip()
            ]
        )[-WORKING_FILE_LIMIT:]

    # --- episodic_notes 层：情景笔记 ---
    episodic_notes = state.get("episodic_notes")
    if not isinstance(episodic_notes, list):
        episodic_notes = []

    # 兼容旧格式：notes 字段迁移到 episodic_notes
    if not episodic_notes and state.get("notes"):
        episodic_notes = [
            _normalize_note(note, index)
            for index, note in enumerate(_ensure_list(state.get("notes", [])))
            if str(note).strip()
        ]
    else:
        normalized_notes = []
        for index, note in enumerate(episodic_notes):
            if isinstance(note, str) and not str(note).strip():
                continue  # 跳过空字符串
            normalized_notes.append(_normalize_note(note, index))
        episodic_notes = normalized_notes
    # 截断到 EPISODIC_NOTE_LIMIT=12 条，只保留最新的
    episodic_notes = episodic_notes[-EPISODIC_NOTE_LIMIT:]
    state["episodic_notes"] = episodic_notes

    # --- file_summaries 层：文件内容摘要 ---
    file_summaries = state.get("file_summaries")
    if not isinstance(file_summaries, dict):
        file_summaries = {}
    normalized_file_summaries = {}
    for path, summary in file_summaries.items():
        path = canonicalize_path(path, workspace_root)
        if isinstance(summary, dict):
            # 当前格式：dict 包含 summary / created_at / freshness
            text = clip(str(summary.get("summary", "")).strip(), 500)
            created_at = str(summary.get("created_at", "")).strip() or now()
            freshness = summary.get("freshness")
            freshness = None if freshness in (None, "") else str(freshness).strip() or None
        else:
            # 旧格式：直接是字符串作为 summary
            text = clip(str(summary).strip(), 500)
            created_at = now()
            freshness = None
        if not path or not text:
            continue  # 跳过无效条目
        normalized_file_summaries[path] = {
            "summary": text,
            "created_at": created_at,
            "freshness": freshness,  # SHA256 哈希，文件变化后旧摘要失效
        }
    state["file_summaries"] = normalized_file_summaries

    # --- next_note_index 层：下一条笔记的序号 ---
    next_note_index = state.get("next_note_index")
    if not isinstance(next_note_index, int) or next_note_index < 0:
        next_note_index = 0
    # 取当前 episodic_notes 中最大的 note_index，确保不重复分配
    max_index = max([note["note_index"] for note in episodic_notes], default=-1)
    state["next_note_index"] = max(next_note_index, max_index + 1)

    # --- 派生字段：与其他层保持一致 ---
    state["task"] = working["task_summary"]
    state["files"] = list(working["recent_files"])
    state["notes"] = [note["text"] for note in episodic_notes]

    # --- durable_topics 层：持久化主题列表 ---
    # 扫描 .pico/memory/ 目录，获取当前有哪些 topic slug
    durable_root = Path(workspace_root) / ".pico" / "memory" if workspace_root is not None else None
    durable_store = DurableMemoryStore(durable_root) if durable_root is not None else None
    state["durable_topics"] = durable_store.topic_slugs() if durable_store is not None else []
    return state


# ========== 记忆操作 API ==========
# 每个函数都先 normalize 再操作，保证状态一致性

# 设置当前任务摘要
def set_task_summary(state, summary, workspace_root=None):
    state = normalize_memory_state(state, workspace_root)
    state["working"]["task_summary"] = clip(str(summary).strip(), 300)
    state["task"] = state["working"]["task_summary"]  # 同步更新派生字段
    return state

# 记录最近访问了哪个文件（移动到列表末尾实现最新化，去重）
def remember_file(state, path, workspace_root=None):
    state = normalize_memory_state(state, workspace_root)
    path = canonicalize_path(path, workspace_root).strip()
    if not path:
        return state
    # 先去除该文件的旧位置（如果有）
    files = [item for item in state["working"]["recent_files"] if item != path]
    files.append(path)  # 添加到末尾（最新访问）
    state["working"]["recent_files"] = files[-WORKING_FILE_LIMIT:]
    state["files"] = list(state["working"]["recent_files"])
    return state

# 追加一条情景笔记
# tags: 标签列表，用于精确匹配召回
# source: 来源标识，如 "user", "delegate", "tool"
# kind: "episodic"（临时）或 "durable"（已提升到持久化）
def append_note(state, text, tags=(), source="", created_at=None, workspace_root=None, kind="episodic"):
    state = normalize_memory_state(state, workspace_root)
    text = clip(str(text).strip(), 500)
    if not text:
        return state  # 空文本不添加

    normalized_tags = _dedupe_preserve_order(
        [str(tag).strip() for tag in _ensure_list(tags) if str(tag).strip()]
    )
    note = {
        "text": text,
        "tags": normalized_tags,
        "source": str(source).strip(),
        "created_at": str(created_at).strip() if created_at else now(),
        "note_index": int(state.get("next_note_index", 0)),
        "kind": str(kind).strip() or "episodic",
    }
    state["next_note_index"] = note["note_index"] + 1  # 递增序号

    # 去重：去除同文本的旧笔记（完全相同则不重复添加），再追加新笔记
    notes = [item for item in state["episodic_notes"] if item["text"] != note["text"]]
    notes.append(note)
    state["episodic_notes"] = notes[-EPISODIC_NOTE_LIMIT:]
    state["notes"] = [item["text"] for item in state["episodic_notes"]]
    return state

# 设置某个文件的摘要（同时记录文件 SHA256 哈希用于 freshness 跟踪）
# 文件内容变化后，旧摘要自动失效（通过 invalidate_stale_file_summaries 清理）
def set_file_summary(state, path, summary, workspace_root=None):
    state = normalize_memory_state(state, workspace_root)
    path = canonicalize_path(path, workspace_root).strip()
    summary = clip(str(summary).strip(), 500)
    if not path or not summary:
        return state
    state["file_summaries"][path] = {
        "summary": summary,
        "created_at": now(),
        "freshness": file_freshness(path, workspace_root),  # 记录当前文件哈希
    }
    return state

# 删除某个文件的摘要（文件被删除或重写时调用）
def invalidate_file_summary(state, path, workspace_root=None):
    state = normalize_memory_state(state, workspace_root)
    path = canonicalize_path(path, workspace_root).strip()
    if not path:
        return state
    state["file_summaries"].pop(path, None)
    return state

# 批量删除所有文件摘要中 freshness 已过期的条目（文件内容发生变化）
# 遍历所有摘要，比较当前文件哈希与记录的 freshness，不匹配则删除旧摘要
def invalidate_stale_file_summaries(state, workspace_root=None):
    state = normalize_memory_state(state, workspace_root)
    invalidated = []
    for path, summary in list(state["file_summaries"].items()):
        current_freshness = file_freshness(path, workspace_root)
        if summary.get("freshness") == current_freshness:
            continue  # 文件没变，保留摘要
        invalidated.append(path)
        state["file_summaries"].pop(path, None)  # 文件变了，删除旧摘要
    return state, invalidated


# 对文件读取结果生成一行短摘要（不存完整内容，只存提示信息）
# 用于在记忆层提醒"刚刚读到了什么"，避免每轮都重新读文件
# 规则：取前三行非空行，用 | 连接，再截断到 limit
def summarize_read_result(result, limit=180):
    lines = [line.strip() for line in str(result).splitlines() if line.strip()]
    if not lines:
        return "(empty)"
    if lines[0].startswith("# "):  # 去掉 markdown 标题行
        lines = lines[1:]
    if not lines:
        return "(empty)"
    summary = " | ".join(lines[:3])  # 取前三行，用 | 连接
    return clip(summary, limit)


# ========== 记忆召回（检索）============
# 根据 query 关键词，从情景记忆和持久化记忆中查找相关笔记
# 排序规则：(精确标签命中, 关键词重叠数, 时间戳, 笔记序号)
# 注意：不使用 embedding，仅基于词集合的简单匹配
def retrieval_candidates(state, query, limit=3, workspace_root=None):
    state = normalize_memory_state(state, workspace_root)
    query_tokens = _tokenize(query)
    ranked = []

    # --- 情景记忆召回 ---
    for note in state["episodic_notes"]:
        note_tags = {tag.lower() for tag in note.get("tags", [])}
        note_tokens = _tokenize(note.get("text", "")) | _tokenize(note.get("source", "")) | note_tags
        exact_tag_match = int(bool(query_tokens & note_tags))   # 标签精确命中=1，否则=0
        keyword_overlap = len(query_tokens & note_tokens)       # 关键词重叠 token 数
        if exact_tag_match == 0 and keyword_overlap == 0:
            continue  # 没有任何匹配，跳过
        recency = _parse_timestamp(note.get("created_at"))
        note_index = int(note.get("note_index", 0))
        # note_index 作为第四排序维度，保证同一次运行内笔记顺序稳定
        ranked.append(((exact_tag_match, keyword_overlap, recency, note_index), note))

    # --- 持久化记忆召回 ---
    if workspace_root is not None:
        durable_store = DurableMemoryStore(Path(workspace_root) / ".pico" / "memory")
        for note in durable_store.retrieval_candidates(query, limit=limit):
            note_tags = {tag.lower() for tag in note.get("tags", [])}
            note_tokens = _tokenize(note.get("text", "")) | _tokenize(note.get("source", "")) | note_tags
            exact_tag_match = int(bool(query_tokens & note_tags))
            keyword_overlap = len(query_tokens & note_tokens)
            recency = _parse_timestamp(note.get("created_at"))
            # note_index=-1 表示来自持久化记忆，优先级低于情景记忆（情景记忆优先）
            ranked.append(((exact_tag_match, keyword_overlap, recency, -1), note))

    ranked.sort(key=lambda item: item[0], reverse=True)
    return [note for _, note in ranked[:limit]]

# 将召回结果格式化为字符串，供模型查看
# 格式："- 相关记忆:" / "- none" / "- 笔记文本"
def retrieval_view(state, query, limit=3, workspace_root=None):
    candidates = retrieval_candidates(state, query, limit=limit, workspace_root=workspace_root)
    lines = ["Relevant memory:"]
    if not candidates:
        lines.append("- none")
        return "\n".join(lines)
    for note in candidates:
        lines.append(f"- {note['text']}")
    return "\n".join(lines)


# ========== 渲染给模型的记忆仪表盘 ==========
# 作用：生成一小段文本注入到下一轮 prompt，让模型知道"上一轮发生了什么"
# 注意：
#   - 只渲染元数据（路径、摘要、计数），不展开笔记正文
#   - 笔记正文按需通过 retrieval_view 召回，不在默认渲染中出现
#   - file_summaries 只展示 freshness 未过期的（文件内容未变化的）
def render_memory_text(state, workspace_root=None):
    state = normalize_memory_state(state, workspace_root)
    lines = [
        "Memory:",
        f"- task: {state['working']['task_summary'] or '-'}",                    # 当前任务摘要
        f"- recent_files: {', '.join(state['working']['recent_files']) or '-'}",  # 最近文件列表
    ]

    summaries = []
    # 检查 recent_files 中每个文件是否有有效摘要（摘要未过期：freshness 匹配）
    for path in state["working"]["recent_files"][:FILE_SUMMARY_LIMIT]:
        summary = state["file_summaries"].get(path, {})
        current_freshness = file_freshness(path, workspace_root)
        if summary.get("summary", "") and summary.get("freshness") == current_freshness:
            summaries.append(f"- {path}: {summary['summary']}")
    if summaries:
        lines.append("- file_summaries:")
        lines.extend(f"  {line}" for line in summaries)
    else:
        lines.append("- file_summaries: -")

    lines.append(f"- episodic_notes: {len(state['episodic_notes'])}")  # 笔记数量（不展开正文）
    durable_topics = state.get("durable_topics", [])
    lines.append(f"- durable_topics: {', '.join(durable_topics) or '-'}")  # 持久化主题列表
    return "\n".join(lines)


# 检查记忆是否为空（全为零值）
# 作用：判断是否需要跳过记忆渲染，减少 prompt 长度
def is_effectively_empty(state, workspace_root=None):
    state = normalize_memory_state(state, workspace_root)
    return (
        not str(state["working"]["task_summary"]).strip()
        and not state["working"]["recent_files"]
        and not state["episodic_notes"]
        and not state["file_summaries"]
    )


# ========== LayeredMemory：包装层，提供面向对象的 API ==========
# 作用：对 normalize_memory_state 返回的 dict 进行 OOP 封装
#       让调用方可以用链式写法: memory.set_task_summary(...).remember_file(...)
#       内部维护 self.state = normalize_memory_state(...) 保证每次操作后状态一致
class LayeredMemory:
    def __init__(self, state=None, workspace_root=None):
        self.workspace_root = workspace_root
        self.state = normalize_memory_state(state, workspace_root)
        # durable_store: 负责将"重要笔记"提升（promote）到 .pico/memory/ 目录持久化
        self.durable_store = DurableMemoryStore(Path(workspace_root) / ".pico" / "memory") if workspace_root is not None else None

    def to_dict(self):
        self.state = normalize_memory_state(self.state, self.workspace_root)
        return self.state

    def canonical_path(self, path):
        return canonicalize_path(path, self.workspace_root)

    def set_task_summary(self, summary):
        self.state = set_task_summary(self.state, summary, self.workspace_root)
        return self

    def remember_file(self, path):
        self.state = remember_file(self.state, path, self.workspace_root)
        return self

    def append_note(self, text, tags=(), source="", created_at=None, kind="episodic"):
        self.state = append_note(
            self.state,
            text,
            tags=tags,
            source=source,
            created_at=created_at,
            workspace_root=self.workspace_root,
            kind=kind,
        )
        return self

    def set_file_summary(self, path, summary):
        self.state = set_file_summary(self.state, path, summary, self.workspace_root)
        return self

    def invalidate_file_summary(self, path):
        self.state = invalidate_file_summary(self.state, path, self.workspace_root)
        return self

    def invalidate_stale_file_summaries(self):
        self.state, invalidated = invalidate_stale_file_summaries(self.state, self.workspace_root)
        return invalidated

    def retrieval_candidates(self, query, limit=3):
        return retrieval_candidates(self.state, query, limit=limit, workspace_root=self.workspace_root)

    def retrieval_view(self, query, limit=3):
        return retrieval_view(self.state, query, limit=limit, workspace_root=self.workspace_root)

    def render_memory_text(self):
        return render_memory_text(self.state, self.workspace_root)

    # 将情景笔记提升为持久化主题
    # promotions = [("topic-slug", "笔记文本"), ...]
    # 返回 (promoted列表, superseded列表)
    def promote_durable(self, promotions):
        if self.durable_store is None:
            return [], []
        self.state = normalize_memory_state(self.state, self.workspace_root)
        promoted, superseded = self.durable_store.promote(promotions)
        self.state = normalize_memory_state(self.state, self.workspace_root)
        return promoted, superseded
