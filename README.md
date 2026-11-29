# 第三课 Agent 学习汇报

**从两版本地文档 Agent，理解通用 Agent、故障恢复与评估**

一句话概括这一课：**同一个本地文档 Agent 做了两版，文档里的那版先跑通记忆和重试，改造版再补上安全边界、日志和工程细节。**

这两版回答三个问题：模型能不能自己选工具；出错后能不能自己纠正；怎样判断它真的做对了。书中第 5 章讲如何把 Agent 做成工程系统，第 6 章讲如何评估，第 2 章讲这套设计思想从何而来。

## 一、两版代码

### 1. 文档版：记忆加错误重试

这一版来自课堂文档 `AGENT学习第3次.md` 的“任务 1”，对应 `01_document_agent.py`。它提供两个工具，`list_dir` 列目录里的 md 和 txt，`read_file` 读文本前 300 个字符；工具注册表 `TOOL_REGISTRY` 记录函数和用途说明；模型被要求只输出 JSON，`thought` 写思考，`action` 写工具名和参数，任务完成时 `name` 写 `finish`。

它的两个核心能力是记忆和重试。`self.memory` 保存每一轮的思考、行动和观察，每次构造提示词都带上历史；`parse_llm_output` 解析失败返回 `None`，`run` 最多重试三次；工具内部捕获异常，返回带 `【错误】`、`【工具异常】` 的字符串，再作为观察交给模型，模型可以据此换一个文件名或换一种做法。

这一版的直白之处也很明显。每一步通过 `return self.run(user_query)` 递归进入下一轮，没有独立的最大步数；重试和递归混在同一个循环里；工具表只有用途说明，不校验参数名；JSON 解析只剥掉代码块外壳，不检查结构；`self.memory` 不主动清空，所以两次 `run` 调用会共享记忆，文档的测试也正是“先列出目录，再读取其中第一个文件”。另外，任何路径都能读，没有安全边界；也没有日志，出错只能靠 print。

## 文档版关键片段

```python
def run(self, user_query: str):
    for retry_round in range(MAX_RETRY):
        prompt = self.build_prompt(user_query)
        llm_raw = call_ollama(prompt)
        parsed = parse_llm_output(llm_raw)

        if parsed is None:
            print(f">>> LLM输出格式错误，重试 {retry_round+1}/{MAX_RETRY}")
            continue

        # ... 执行工具、写入 memory ...

        return self.run(user_query)   # 递归进入下一步
```

### 2. 改造版：把“能用”做成“敢用”

改造版就是 `02_optimized_agent.py`。它首先改掉了递归：`run` 变成 `for step in range(MAX_STEPS)` 的循环，每一步内部再做最多三次 JSON 重试，失败原因写进 `feedback` 带进下一次提示词。解析从“剥壳后尽量解析”升级为严格验收，顶层必须恰好是 `thought` 和 `action`，类型也必须正确；工具调用前同时校验参数名和参数类型。

记忆改成任务内使用：每个任务开头清空，只保留最近 10 条，防止长任务把提示词撑爆。这里的取舍和文档版不同——文档版靠不清空记忆实现“两轮对话记忆”，改造版放弃了跨任务记忆，换来任务之间互不干扰。

安全上新增 `safe_path`，路径必须落在项目目录内，同时把“当前目录”“当前路径”归一化成 `.`。这个改动有真实依据：`agent.log` 记录过模型把 `folder_path` 传成“当前目录”，工具返回“目录不存在”；加了兼容后，“列出当前目录下的文件”才稳定通过。

可观测性上，每一步写入 `agent.log`；工具新增 `count_lines`，从两个变三个。文档末尾的三个可选改造点——限制记忆长度、增加日志输出、新增统计文件行数的工具——在这一版里全部落地；`safe_path` 和类型校验则是文档之外新增的。程序最后跑三个任务：列出当前目录的文件、读取学习笔记、统计行数。

## 改造版 Agent 完整代码

```python
import requests
import json
import logging
from pathlib import Path

# ================= 配置 =================

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:7b"

MAX_RETRY = 3
MAX_STEPS = 10
MAX_MEMORY = 10
MAX_FILE_CHARS = 300

BASE_DIR = Path.cwd().resolve()


# ================= 日志 =================

logging.basicConfig(
    filename="agent.log",
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    encoding="utf-8"
)


# ================= 安全路径 =================

def safe_path(path):

    # 模型有时会把“当前目录”当成路径字面量传进来
    if path in ("", ".", "./", "当前目录", "当前路径"):
        path = "."

    path = path.replace("当前目录/", "").replace("当前路径/", "")

    target = (BASE_DIR / path).resolve()

    if not target.is_relative_to(BASE_DIR):
        raise ValueError("禁止访问项目目录以外的文件")

    return target


# ================= 工具 =================

def list_dir(folder_path):

    try:
        folder = safe_path(folder_path)

        if not folder.exists():
            return "【错误】目录不存在"

        if not folder.is_dir():
            return "【错误】不是目录"

        files = [
            f.name for f in folder.iterdir()
            if f.is_file()
            and f.suffix.lower() in (".txt", ".md")
        ]

        return f"目录文件：{files}"

    except Exception as e:
        return f"【工具异常】{e}"


def read_file(file_path):

    try:
        path = safe_path(file_path)

        if not path.exists():
            return "【错误】文件不存在"

        if not path.is_file():
            return "【错误】不是普通文件"

        if path.suffix.lower() not in (".txt", ".md"):
            return "【错误】只允许读取txt和md文件"

        with path.open("r", encoding="utf-8") as f:
            content = f.read(MAX_FILE_CHARS + 1)

        return content[:MAX_FILE_CHARS]

    except Exception as e:
        return f"【工具异常】{e}"


def count_lines(file_path):

    try:
        path = safe_path(file_path)

        if not path.exists() or not path.is_file():
            return "【错误】文件不存在"

        if path.suffix.lower() not in (".txt", ".md"):
            return "【错误】只允许统计txt和md文件"

        with path.open("r", encoding="utf-8") as f:
            count = sum(1 for _ in f)

        return f"文件共 {count} 行"

    except Exception as e:
        return f"【工具异常】{e}"


# ================= 工具注册表 =================

TOOL_REGISTRY = {

    "list_dir": {
        "func": list_dir,
        "desc": "列出目录下的md和txt文件",
        "args": {"folder_path": str}
    },

    "read_file": {
        "func": read_file,
        "desc": "读取文本文件前300个字符",
        "args": {"file_path": str}
    },

    "count_lines": {
        "func": count_lines,
        "desc": "统计文本文件行数",
        "args": {"file_path": str}
    }
}


# ================= 模型调用 =================

def call_ollama(prompt):

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.2}
        },
        timeout=120
    )

    response.raise_for_status()

    return response.json()["response"]


# ================= JSON解析 =================

def close_unclosed_braces(text):
    # 模型输出较长时偶尔会漏掉结尾的}，按括号配对情况补齐
    depth = 0
    in_string = False
    escaped = False

    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1

    return text + "}" * max(depth, 0)


def parse_llm_output(raw):

    text = raw.strip()

    if text.startswith("```"):
        lines = text.splitlines()
        lines = lines[1:]

        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]

        text = "\n".join(lines)

    try:
        # strict=False 允许字符串内出现换行等控制字符
        data = json.loads(close_unclosed_braces(text), strict=False)

        if not isinstance(data, dict):
            return None

        if set(data.keys()) != {"thought", "action"}:
            return None

        if not isinstance(data["thought"], str):
            return None

        action = data["action"]

        if not isinstance(action, dict):
            return None

        if set(action.keys()) != {"name", "args"}:
            return None

        if not isinstance(action["name"], str):
            return None

        if not isinstance(action["args"], dict):
            return None

        return data

    except (json.JSONDecodeError, TypeError):
        return None


# ================= Agent =================

class DocumentAgent:

    def __init__(self):
        self.memory = []

    # 短期记忆
    def save_memory(self, thought, action, observation):

        self.memory.append({
            "thought": thought,
            "action": action,
            "observation": observation
        })

        self.memory = self.memory[-MAX_MEMORY:]

    # 构造提示词
    def build_prompt(self, query, feedback=""):

        tools_doc = "\n".join(
            f'{name}({", ".join(sorted(info["args"]))}) - {info["desc"]}'
            for name, info in TOOL_REGISTRY.items()
        )

        return f"""
你是一个专业的本地文档Agent。

可用工具（调用时args的参数名必须与下面完全一致）：
{tools_doc}

必须只输出合法JSON。

格式：
{{
 "thought":"思考内容",
 "action":{{
   "name":"工具名称",
   "args":{{}}
 }}
}}

如果任务完成：
{{
 "thought":"任务完成",
 "action":{{
   "name":"finish",
   "args":{{"result":"不超过50字的最终答复"}}
 }}
}}

规则：
1. 调用工具时，args的参数名必须与上面工具定义完全一致，不要改名或增加参数。
2. 如果历史记录中最后一个observation是工具成功返回的结果，且已经满足任务需要，
   必须立即使用finish结束，禁止重复调用同一个工具。
3. finish的result不能为空，必须是给用户的最终答复，不超过50字：列表任务直接列出文件名；
   读取任务用一两句话概括文件内容，不要整段复制，也不要说"内容见历史记录"。

历史记忆：
{json.dumps(self.memory, ensure_ascii=False)}

错误反馈：
{feedback}

用户任务：
{query}
"""

    # 工具执行和参数校验
    def execute_tool(self, action):

        name = action["name"]
        args = action["args"]

        if name not in TOOL_REGISTRY:
            return f"【错误】工具不存在：{name}"

        tool = TOOL_REGISTRY[name]

        if set(args.keys()) != set(tool["args"].keys()):
            return "【错误】工具参数名称不匹配"

        for key, expected_type in tool["args"].items():

            if not isinstance(args[key], expected_type):
                return f"【错误】参数类型不正确：{key}"

        try:
            return tool["func"](**args)

        except Exception as e:
            return f"【工具异常】{e}"

    # 主执行流程
    def run(self, query):

        self.memory = []
        feedback = ""

        for step in range(MAX_STEPS):

            data = None

            # JSON自动重试
            for retry in range(MAX_RETRY):

                prompt = self.build_prompt(query, feedback)

                try:
                    raw = call_ollama(prompt)
                except Exception as e:
                    print("模型调用失败：", e)
                    logging.exception("模型调用失败")
                    return

                data = parse_llm_output(raw)

                if data is not None:
                    break

                feedback = (
                    "JSON格式错误，请重新输出合法JSON：result不要超过50字，"
                    "并确保JSON有完整的结尾括号。"
                )

                logging.warning("JSON解析失败")

            if data is None:
                print("达到最大JSON重试次数")
                return

            thought = data["thought"]
            action = data["action"]

            print(f"\n第 {step + 1} 步")
            print("Thought:", thought)
            print("Action:", action)

            # 完成任务
            if action["name"] == "finish":

                result = action["args"].get("result", "")

                if isinstance(result, dict):
                    result = result.get("result", "")

                if not result and self.memory:
                    result = self.memory[-1].get("observation", "")

                self.save_memory(
                    thought,
                    action,
                    result
                )

                print("任务完成：", result)
                return

            # 执行工具
            observation = self.execute_tool(action)

            print("Observation:", observation)

            # 保存记忆
            self.save_memory(
                thought,
                action,
                observation
            )

            # 写入日志
            logging.info(
                "Step=%s Thought=%s Action=%s Observation=%s",
                step + 1,
                thought,
                action,
                observation
            )

            if "【错误】" in observation or "【工具异常】" in observation:
                feedback = observation
            else:
                feedback = ""

        print("达到最大执行步数，任务停止")


# ================= 运行入口 =================

if __name__ == "__main__":

    agent = DocumentAgent()

    agent.run("列出当前目录下所有md和txt文件")

    agent.run("读取notes目录中的学习笔记.md")

    agent.run("统计notes目录中学习笔记.md的行数")
```

### 3. 两版与书籍知识的联系

两版对应书中的两个层次。文档版对应最基础的 Agent 循环、工具注册，以及故障恢复的雏形：重试、结构化反馈、错误即观察。改造版对应安全与可观测性：`safe_path` 是最小权限和“约束优先于指导”，`agent.log` 是最小的执行追踪，滑动窗口则是上下文压缩最朴素的版本。

两版合起来，就是一个微型 Harness：上下文、工具、约束、验证和纠正都各有一点雏形。还没做的部分也很清楚：没有写文件、编辑文件和执行代码的工具，所以离第 5 章说的 Coding Agent 还有距离；也没有评估集，判断好坏仍然停留在“看输出像不像”的阶段。

## 二、书籍学习总结：从“写代码”到“评估 Agent”

### 1. 通用 Agent 的核心是 Coding Agent 加文件系统

第 5 章判断：以开放任务为目标的通用 Agent，核心是 Coding Agent 加文件系统。因为 PPT、Word、PDF、图表、网页、视频底层都是代码，生成代码比模拟鼠标操作更省时、更便宜、更稳定；客服这类封闭任务的架构核心是业务流程，但会写代码仍是底线能力。一个基础 Coding Agent 只需七件工具：代码解释器、终端、读/写/编辑文件、按文件名搜索的 Glob、按内容搜索的 Grep。工具不在多，在组合。文件系统也不只是硬盘，而是记忆和知识中枢：OpenClaw 用 `MEMORY.md`、按日期的 Markdown、`SOUL.md` 存事实、日志和身份，选 Markdown 是因为人可读可改、保留时间顺序、能用 Git 回滚。

### 2. 安全：致命三要素与信任边界

书里引用“致命三要素”：能访问私有数据、暴露于不可信内容、有对外通信能力，三条齐备就构成攻击闭环；作者补充持久记忆是放大器，恶意指令可跨会话潜伏。防御包括沙盒默认断网、源码只读、凭证不挂载、资源限额，命令要做语义解析而不是关键字黑名单，以及把忠诚对象钉死——主人指令优先，外部内容只当数据。最终原则是：当 AI 写的代码也不可信时，可靠约束要放在人类审查过的 schema 和数据层，而不是生成的代码里。

### 3. 工作流程与 Harness 工程

推荐流程是项目文档化、需求澄清、写设计文档、编码测试、审查交付；现实中多为反应式迭代，简单任务跳过设计文档。`CLAUDE.md`、`AGENTS.md` 这类项目指令文件是项目级系统提示，约定构建命令、风格和禁区。Harness 解释了 Coding Agent 为什么成熟：不是模型强，而是测试、Lint、类型检查、Git 构成现成的基础设施。四个组件是验收基线、执行边界、反馈信号、回退手段；四条原则是约束优先于指导、验证自动化、反馈快而结构化、回退可靠。还要防过程性错误：删库重建“修好”了故障，但数据没了，所以护栏要约束动作，不只是结果。

### 4. 故障与错误恢复

故障分四层：API 限流超时、工具幻觉调用与参数畸形、上下文溢出、控制流死循环和死亡螺旋。检测时先问值不值得重试：限流抖动可重试，参数和权限错误重试无意义。再检测无进展模式，比如对工具名加参数做指纹、连续失败计数、空闲看门狗。恢复分三级：静默重试、降级或接续、最后暴露给用户。工具错误不终止会话，而是作为结构化结果回到上下文让模型自行纠正；每条恢复路径都要有熔断，防止恢复逻辑变成新的问题。结论是：可靠性不取决于模型不犯错，而取决于每类错误都有检测、恢复和终止路径。

### 5. 代码作为元能力

代码是“能创造其他能力的能力”，书里给了六个方向：作为思考工具让解释器精确计算；作为业务规则约束，用数据库真值做最后校验；驱动多媒体生成，用 Slidev 做 PPT、Blender 做视频，配合提议者-审核者互相检查；作为系统适配器连接没有 SDK 的系统；生成界面，输出声明式界面清单或动态表单；以及 Agent 自举，用代码修复和创建同类 Agent，最好基于高质量范例修改而不是从零写。

### 6. 评估：对象、环境与数据集

第 6 章强调，评估对象是模型加 Harness 的组合，要区分模型能力不足和 Harness 设计缺陷，可以固定 Harness 换模型，也可以做消融。评估环境有五个要素：数据集、环境状态、工具接口、评分标准、执行协议；工具调用型按可执行标准验证，人机交互型以 τ-bench 为代表，核心是渐进式信息透露，让 Agent 主动澄清需求。数据集要在明确与开放、真实与可控、多样与系统、成本与覆盖之间取舍，还要防数据泄漏——评估题进了训练集，测的就是记忆力而不是能力。难度分层有诊断价值。

### 7. 指标与 LLM-as-a-Judge

过程指标看行动合法率、工具正确率、路径效率、成本和延迟；结果指标最容易混的是 Pass@k（能不能做到）、Pass^k（稳不稳定）和 Best@k（质量上限），回归测试用 Pass^k。开放式任务用 LLM-as-a-Judge，按 Rubric 打分：基于专家知识、全面覆盖、分权重并设一票否决、每项可验证；幻觉应设为否决项。评判模型有长度偏差和同源偏见，对策是控制长度、定期审计，并用不同模型家族的评委交叉判断。

### 8. 选型、成本与统计显著性

选型要看延迟、成本、稳定性和预算曲线。成本是累加的，历史每轮重发，工具返回还会重复计费。八轮任务实测：稳定前缀省 28.3%，压缩历史省 17.5%，两者同开只省 30%，因为压缩也缩短了可命中的缓存前缀，所以优化要组合实测、不能相加。分数差异还要看显著性：一百题、70% 成功率的标准误约 4.6%，所以“73% 对 70%”在噪声内；配对分析比两个成功率相减更灵敏，同时验证多个假设还要考虑多重比较。

### 9. 可观测性与从报告到改进

一次任务是一条 Trace，每次模型或工具调用是一个 span，标准是 OpenTelemetry 和 OpenInference。追踪数据最有价值的去向是回流成评估资产，把生产失败案例脱敏后变成回归用例。AndroidWorld 的案例演示了闭环：加提示没用，换更完整的界面元素树把成功率从 25% 提到 100%，但 token 翻倍，再删无意义节点后保持成功率、token 减半。结论是提示补不回没看到的信息，输入不是越多越好，一轮小证据只能支持同规模的下一步。

### 10. 发展史：从符号主义到现代 Agent

《Hello-Agents》第 2 章把历史串成一条“问题驱动”的线。符号主义相信智能就是符号操作，专家系统用 IF-THEN 规则，MYCIN 用约六百条规则诊断血液感染，SHRDLU 首次把语言、记忆、规划和行动集成在一起。但它遇到知识获取瓶颈、常识缺失、框架问题和脆弱性；ELIZA 用“正则到模板”的表制造了“懂你”的错觉，却不懂语义、没有状态、规则一多就组合爆炸。

明斯基的心智社会提出另一种思路：智能来自大量简单无心单元的协作和涌现。之后联结主义用神经网络让 Agent 学会感知，强化学习让它学会决策，预训练则把世界知识和推理压进权重，还带来了上下文学习和思维链等涌现能力。现代 Agent 的循环——感知、思考、行动、观察——正是三条线索的融合：符号主义留下规则约束，联结主义贡献大模型，行为主义演化成强化学习与后训练。

总体来说，这一课让我看到同一个程序可以分三层来看。作为 ReAct 循环，它和第一课的思路一致；作为工程系统，重试、反馈、沙箱和日志对应书里的故障恢复与 Harness；作为被评估的对象，它还需要数据集、指标和可观测性，才能证明自己真的变好。下一步最值得做的，是给它加上写文件和执行代码的工具，同时用一个小评估集和 Pass^k 来测，而不是只靠打印结果判断对错。# OpenGL-Backrooms-Project
