# bilingual_rag · 中英双语 RAG 知识库

> 基于 **LangChain 1.2** + **ChromaDB** 的中英文混合检索增强生成（RAG）项目。
> 开箱即用：无需任何 API Key 即可完成「分片 → 向量化 → 混合检索 → 引用式回答」全流程；
> 配置 Key 后可切换到语义向量模型与大语言模型。
>
> 🗺️ **流程脑图**：[docs/rag_flow_mindmap.png](docs/rag_flow_mindmap.png)（各 Python 模块/配置在链路中的位置）
> · 可编辑版：[docs/rag_flow_mindmap.md](docs/rag_flow_mindmap.md)（含配置优先级说明）

---

## 1. 功能特性

| 能力 | 说明 |
| --- | --- |
| 中英文分片 | 按语种自动选择分隔符（`。！？` / `. ! ?`），以「双语 token」计量 chunk 大小，自动合并碎片、去重、截断 |
| 中文文本预处理 | PDF 断行复原（`体重为\n78 公斤` → `体重为78 公斤`）、英文连字符换行修复、全角/零宽字符归一化、页眉页脚与页码剔除 |
| 多格式加载 | PDF（逐页，保留页码）、TXT、Markdown（按标题切分并保留章节路径）、DOCX（可选） |
| 扫描件 OCR | 无文本层的 PDF 自动 OCR（Windows 用系统自带引擎，Linux/macOS 用 Tesseract），结果按文档哈希缓存，并按行清洗时间戳/网址/站点标题等噪声 |
| 向量化 | 三种后端：离线哈希向量（零依赖）、OpenAI 兼容 API（OpenAI / DashScope / SiliconFlow / Ollama / vLLM）、本地 sentence-transformers |
| 向量库 | ChromaDB 持久化集合；自动检测向量模型变更，提示重建索引 |
| 混合检索 | 向量召回 + BM25（jieba 中文分词）双路，RRF / 加权融合，语种加权，MMR 多样性，相邻分片扩展 |
| 检索质量 | LLM 查询扩展（多实体拆分子查询）+ 多查询 RRF 融合 + LLM 相关性重排 + **聚合问题多跳汇总** + **列举问题全量枚举** + 证据不足拒答 / 可选模型知识兜底 |
| 引用式回答 | 上下文编号 + `[1]` 引用；回答末尾附来源文件 / 页码 / 相似度；上下文出现截断时引用仍与可见片段对齐 |
| 双模式生成 | 有 LLM：LangChain LCEL 链式调用，支持流式输出；无 LLM：抽取式回答（原文摘录 + 引用），完全离线可用 |
| 多轮对话 | 聊天历史 + 问题改写（LLM 模式下把追问改写成独立问题） |
| 增量索引 | 文件 SHA-1 清单，只处理变化文件；删除文件自动清理；`--dry-run` 查看计划；清单与存储不一致时自愈；UI 有「增量索引」按钮与进度条 |
| 评估 | 15 条中英文问题集，输出 hit@k / recall@k / page hit / MRR / 上下文覆盖 / 引用准确率 |
| 接口 | CLI（index/ask/chat/search/stats/check/eval/serve/reset）+ FastAPI + 内置网页 UI（流式、引用卡片、过滤、重建索引） |
| 缓存 | 答案 LRU 缓存 + BM25 索引磁盘缓存，重启无需重新分词 |
| 配置管理 | 单一 `rag_config.yaml` 管理向量库/分块/检索/OCR/API，支持 `${VAR}` 展开、未知字段告警、`brag config` 查看生效值与来源；命令行 > 环境变量 > YAML |
| 兼容性降级 | 若 chromadb 原生扩展在旧 CPU 上崩溃，自动回退到内置 numpy 向量库并继续工作 |

---

## 2. 目录结构

```
rag/
├─ input/                        # 你的资料（已放置 健康档案.pdf / llama2.pdf）
├─ data/                         # 运行时生成：向量索引、清单、缓存、日志
│  ├─ chroma/                    #   Chroma 持久化目录（或本地向量库 JSONL）
│  ├─ manifest.json              #   文件清单（增量索引）
│  └─ bm25-<collection>.pkl      #   BM25 分词缓存
├─ eval/questions.jsonl          # 评估问题集（中英各半 + 跨语言用例）
├─ tests/                        # 单元测试 / 端到端测试 / API 测试
├─ bilingual_rag/
│  ├─ config.py                  # 配置加载：rag_config.yaml + .env + 环境变量 + 命令行
│  ├─ console.py                 # 控制台编码/颜色处理（避免 Windows 乱码）
│  ├─ locking.py                 # 跨进程文件锁（索引并发保护）
│  ├─ loaders.py                 # PDF / TXT / MD / DOCX 解析
│  ├─ chunking.py                # 中英文分片
│  ├─ text_utils.py              # 语言识别、清洗、分词、句子切分
│  ├─ embeddings/                # hash / api / local 三种向量化后端
│  ├─ store.py                   # Chroma 封装（增量写入、元数据过滤、维度校验）
│  ├─ local_store.py             # 兼容接口的本地 numpy 向量库（降级用）
│  ├─ vectorstore.py             # 向量库工厂 + chromadb 可用性探测
│  ├─ retrieval/bm25.py          # BM25（jieba 分词 + 磁盘缓存）
│  ├─ retrieval/hybrid.py        # 混合检索：RRF / 加权 / MMR / 邻居扩展
│  ├─ prompts.py                 # 中英双语提示词与上下文渲染
│  ├─ llm.py                     # OpenAI 兼容对话模型
│  ├─ engine.py                  # 核心引擎：索引、检索、回答、流式、缓存
│  ├─ evaluation.py              # 评估指标与报表
│  ├─ cli.py                     # 命令行入口
│  ├─ api.py                     # FastAPI 服务
│  └─ static/index.html          # 网页 UI（单文件，无 CDN 依赖）
├─ rag_config.yaml               # 主配置文件（向量库/分块/检索/OCR/API，详见第 4 节）
├─ requirements.txt              # 运行依赖（Python 3.11–3.13）
├─ requirements-local.txt        # 可选：本地向量模型（torch / sentence-transformers）
├─ requirements-ocr.txt          # 可选：扫描版 PDF 的 OCR 支持
├─ requirements-dev.txt          # 可选：测试依赖
├─ run.cmd / run.sh              # 启动器：自动使用 .venv，避免用错 Python
├─ 启动服务.cmd                    # Windows 双击启动服务并打开浏览器
├─ 重建索引.cmd                    # Windows 双击重建索引（含 OCR）并显示统计
├─ .env.example                  # 密钥/机器差异模板（.env 优先级高于 YAML）
└─ pyproject.toml                # 可 pip install -e . 安装为 `brag` 命令
```

---

## 3. 快速开始

```bash
# 1) 建议 Python 3.11 / 3.12 / 3.13（chromadb 依赖暂无 3.15 轮子）
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 2) 安装依赖（务必用激活后的 venv 里的 pip）
pip install -r requirements.txt

# 3) 配置（可选）：结构性参数在 rag_config.yaml，密钥在 .env
#    Windows: copy .env.example .env
cp .env.example .env

# 4) 建立索引（递归读取 input/）
python -m bilingual_rag.cli index

# 5) 提问（中文 / English）
python -m bilingual_rag.cli ask "张三九的血压和血糖情况如何？医生有什么建议？"
python -m bilingual_rag.cli ask "How many parameters do the released Llama 2 models have?"

# 6) 网页 UI（http://127.0.0.1:8000/ui）
python -m bilingual_rag.cli serve
```

> **不想每次激活 venv？** 根目录提供了快捷脚本，会自动使用 `.venv`：
> `run.cmd index`、`run.cmd ask "..."`、`run.cmd serve`（macOS/Linux 用 `./run.sh`）。
> 它不受系统默认 Python 版本影响，也不会因为用了 3.15 的 `python` 而报缺依赖。
>
> **Windows 双击启动**：直接双击 `启动服务.cmd`，会自动起服务并打开
> <http://127.0.0.1:8000/ui>；想换端口就用命令行 `启动服务.cmd 8010`。
>
> **`brag` 命令**：项目已以可编辑方式装入 `.venv`，激活后可直接
> `brag index` / `brag ask "..."` / `brag serve`，等价于 `python -m bilingual_rag.cli`。

零配置模式说明：不配置任何 Key 时，向量化使用离线哈希向量、回答使用抽取式模式。
这样能立刻验证整条链路；要获得语义检索与自然语言总结，按第 4 节配置 API 或本地模型即可。

---

## 4. 配置说明

配置优先级（低 → 高）：

```
代码默认值  <  rag_config.yaml  <  环境变量 / .env  <  命令行参数
defaults    <  rag_config.yaml  <  environment/.env  <  CLI flags
```

因此：**结构性参数**（分片、检索、向量库、OCR、API）写在 YAML 里便于维护；
**密钥和机器差异**留在 `.env`；临时试验用命令行参数覆盖。

### 4.1 主配置文件 `rag_config.yaml`

所有关键参数集中在这一个文件（[rag_config.yaml](rag_config.yaml)），修改后 CLI 立即生效，
Web 服务需重启一次。

| 配置段 | 作用 | 主要字段 |
| --- | --- | --- |
| `paths` | 路径 | `input_dir`、`data_dir`、`chroma_dir`、`ocr_cache_dir` |
| `collection` | 向量库 | `name`（collection 名）、`backend`（auto/chroma/local） |
| `chunking` | 文档分块 | `chunk_size`、`chunk_overlap`、`min_chunk_tokens`、`max_chunk_chars`、`add_context_header`、`strip_boilerplate`、`suffixes` |
| `embedding` | 向量化 | `provider`（hash/api/local）、`model`、`dim`、`batch_size`、`device`、`normalize`、`base_url`、`api_key` |
| `llm` | 大模型 | `provider`（none/api）、`model`、`base_url`、`api_key`、`temperature`、`max_tokens`、`timeout` |
| `retrieval` | 检索策略 | `top_k`、`candidate_k`、`fusion`（rrf/weighted）、`alpha`、`rrf_k`、`use_bm25`、`use_mmr`、`mmr_lambda`、`lang_boost`、`neighbor_window`、`max_context_chars`、`answer_cache_size` |
| `ocr` | 扫描件 OCR | `mode`、`backend`、`dpi`、`min_chars`、`lang`、`tesseract_cmd` |
| `api` | 服务 | `host`、`port` |
| `logging` | 日志 | `level`、`colors` |

要点：

- **相对路径**以 YAML 文件所在目录为基准（默认就是项目根目录），整个目录可一起搬移；
- **`${VAR}` 展开**：`api_key: ${BRAG_LLM_API_KEY}` 从环境变量取值，
  `${VAR:-默认值}` 提供兜底，密钥因此可以继续留在 `.env`；
- **换配置文件**：`BRAG_CONFIG=D:\conf\prod.yaml` 或命令行 `--config D:\conf\prod.yaml`；
- **查看最终生效值**：

  ```bash
  python -m bilingual_rag.cli config          # 生效配置 + 每个值来自文件/环境/命令行
  python -m bilingual_rag.cli config --json   # 机器可读（密钥已掩码）
  ```

- **拼错字段不会静默失效**：未知配置段/字段会以 warning 列在 `brag config` / `brag check` 输出里；
  YAML 语法错误或类型不合法会直接报 `ConfigError` 并指出文件与字段。

### 4.2 向量化后端

| `BRAG_EMBED_PROVIDER` | 说明 | 需要网络 |
| --- | --- | --- |
| `hash`（默认） | 字符 n-gram 特征哈希，1024 维，确定性、离线、快；**关键词级**匹配 | 否 |
| `api` | OpenAI 兼容 `/v1/embeddings`，语义检索质量最好 | 是 |
| `local` | sentence-transformers 本地模型（`requirements-local.txt`） | 首次下载模型 |

```dotenv
# 阿里云百炼（中文效果好）
BRAG_EMBED_PROVIDER=api
BRAG_EMBED_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
BRAG_EMBED_MODEL=text-embedding-v4
BRAG_EMBED_API_KEY=sk-xxxx

# 硅基流动 / BGE-M3（中英跨语言）
# BRAG_EMBED_BASE_URL=https://api.siliconflow.cn/v1
# BRAG_EMBED_MODEL=BAAI/bge-m3

# 本地（需 pip install -r requirements-local.txt）
# BRAG_EMBED_PROVIDER=local
# BRAG_EMBED_MODEL=BAAI/bge-small-zh-v1.5
```

> 更换向量模型后**必须**重建索引，否则维度/语义空间不一致：
> `python -m bilingual_rag.cli index --rebuild`（引擎会主动检测并报错提示）。

YAML 里等价写法（推荐，密钥仍用环境变量）：

```yaml
embedding:
  provider: api
  base_url: https://dashscope.aliyuncs.com/compatible-mode/v1
  model: text-embedding-v4
  api_key: ${BRAG_EMBED_API_KEY}
```

### 4.3 大模型

```yaml
# rag_config.yaml
llm:
  provider: api
  base_url: https://api.deepseek.com/v1
  model: deepseek-flash        # DeepSeek-V4.1-Flash-1017（详见 5.5）
  api_key: ${BRAG_LLM_API_KEY}
```

也可以继续用环境变量（同名参数，优先级更高）：

```dotenv
BRAG_LLM_PROVIDER=api
BRAG_LLM_BASE_URL=https://api.deepseek.com/v1
BRAG_LLM_MODEL=deepseek-flash
BRAG_LLM_API_KEY=sk-xxxx
```

也支持只设置 `OPENAI_API_KEY` / `OPENAI_BASE_URL`，程序会自动选用 `api` 后端。

### 4.4 分片与检索

```yaml
# rag_config.yaml
chunking:
  chunk_size: 600          # 双语 token：1 汉字 ≈ 1 英文单词 ≈ 1 token
  chunk_overlap: 100
retrieval:
  top_k: 5                 # 最终送给模型的片段数
  candidate_k: 30          # 每个检索分支的候选数
  fusion: rrf              # rrf | weighted
  alpha: 0.6               # 向量分支权重（BM25 为 1-alpha）
  use_mmr: true            # 抑制近似重复片段
  neighbor_window: 1       # 命中片段前后各带 1 个相邻片段
  # --- 检索质量 / retrieval quality ---
  query_expansion: true    # 大模型把问题拆成多条子查询
  expansion_count: 6       # 子查询条数（1-10）
  rerank: auto             # auto | llm | none（有大模型时用 LLM 重排）
  rerank_candidates: 20    # 送入重排的候选数
  min_score: 0.0           # 融合分数低于此值 → 判定资料不足
  agentic_retrieval: auto  # 聚合问题自动逐子问题取证：auto | on | off
  per_entity_k: 2          # 每个子问题保留的证据条数
llm:
  grounded_only: true      # true=只按知识库回答；false=可用模型知识（会标注）
  thinking: auto           # DeepSeek 思考模式：auto=关闭（快）/ on（更深但慢）
```

对应的环境变量覆盖方式（临时试验用）：

```dotenv
BRAG_CHUNK_SIZE=400
BRAG_TOP_K=8
BRAG_FUSION=weighted
```

---

## 5. 使用方式

### 5.1 命令行

| 命令 | 作用 |
| --- | --- |
| `index` | 增量索引；`--rebuild` 全量重建，`--force` 强制重解析，`--files a.pdf b.md` 只索引指定文件，`--no-prune` 保留已删除文件的分片 |
| `ask "问题"` | 单次问答；`-k 5` 片段数，`--lang zh\|en`，`--source 健康档案.pdf`，`--json`，`--show-context`，`--no-cache` |
| `chat` | 多轮对话；`/clear` `/k 8` `/sources` `/stats` `/exit` |
| `search "查询"` | 只做检索，不调用模型；`--full` 打印完整片段 |
| `stats` | 知识库统计（分片数、语种分布、文件分布、向量维度、LLM 状态） |
| `check` | 自检：依赖版本、向量后端连通性、API Key、资料目录 |
| `eval` | 运行评测集，输出指标表；`--json data/eval.json` 保存报告 |
| `serve` | 启动 API + 网页 UI（默认 `127.0.0.1:8000`） |
| `reset --yes` | 清空索引 |

### 5.2 Python 调用

```python
from bilingual_rag import RagEngine, Settings

engine = RagEngine(Settings.from_env())
engine.index()                                  # 或 engine.index(rebuild=True)

answer = engine.ask("张三九的BMI是多少？", k=5)
print(answer.text)
for citation in answer.citations:
    print(citation.marker, citation.source, citation.page, citation.snippet[:60])

for event in engine.stream_answer("What is grouped-query attention?"):
    if event["type"] == "token":
        print(event["text"], end="")

hits = engine.search("Llama 2 参数量", k=3)     # 纯检索
```

### 5.3 REST API

启动后访问 `http://127.0.0.1:8000/docs` 查看交互式文档。

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/health` | 健康检查、分片数、后端类型 |
| GET | `/api/stats` | 知识库统计 |
| POST | `/api/search` | `{query, k, lang, source}` 纯检索；`sources: [...]` 可传多个文件 |
| POST | `/api/ask` | `{question, k, lang, source, sources, use_cache}` 问答，返回 `answer` + `citations` + `timings_ms` |
| POST | `/api/ask/stream` | 同上，SSE 流式：`citations` → `token`* → `done` |
| POST | `/api/index` | `{rebuild, force, prune, wait}` 增量/重建索引；默认后台执行，`wait:true` 同步返回 |
| GET | `/api/index/status` | 索引进度：`state/current/total/current_file/chunks_added/progress/report` |
| GET | `/api/index/plan` | 增量计划：每个文件的 `action`（new/changed/unchanged/missing_chunks） |
| GET | `/ui` | 内置网页 UI |

> 启用 `api.auth` 后，上表所有 `/api/*` 都需要 `X-API-Token: <口令>`（或 `Authorization: Bearer <口令>`）；
> `/ui`、`/docs` 本身不需要口令。详见 [5.7 局域网访问与访问口令](#57-局域网访问手机--其他电脑--访问口令)。

**网页文件筛选（v3.4）**：工具栏「文件」下拉改为**可搜索的多选面板**——

- 顶部输入框按**文件名模糊匹配**（大小写不敏感，空格分隔多个关键词需全部命中），
  例如输入 `射雕英雄` 只显示射雕英雄传（一）～（四）；
- 过滤框下方有**「全选匹配」**复选框（或直接在输入框按 **Enter**）：一次勾选当前匹配的全部文件，
  并显示「匹配 N 个」；已部分勾选时复选框为半选状态，取消勾选只移除匹配项；
- 每个文件名前有**复选框**，可勾选多个文件同时检索；勾选「全部文件」清空选择；
- 选中项显示为「已选 N 个文件」，请求体发送 `sources: ["...","..."]`，
  后端用 Chroma/本地过滤的 `{"source": {"$in": [...]}}` 实现（`where_of()`）。

```bash
curl -X POST http://127.0.0.1:8000/api/search \
  -H "Content-Type: application/json" \
  -d '{"query":"郭靖 降龙十八掌","k":6,"sources":["金庸作品集三联版全36册/金庸作品集(06)：射雕英雄传(二).pdf","金庸作品集三联版全36册/金庸作品集(07)：射雕英雄传(三).pdf"]}'
```

```bash
curl -X POST http://127.0.0.1:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "张三九的空腹血糖是多少？", "k": 3}'
```

---

### 5.4 扫描版 PDF 与 OCR

扫描件（截图式 PDF）没有文本层，`pypdf` 提取为空，这类文件以前会被跳过、不入库。现在会自动 OCR：

```bash
pip install -r requirements-ocr.txt     # 一次性安装（Windows 用系统自带 OCR 引擎）
python -m bilingual_rag.cli index       # 无需其它参数
```

- **Windows**：使用系统自带的 `Windows.Media.Ocr`（`winsdk`），无需安装额外程序，
  中文识别使用系统语言包 `zh-Hans-CN`；**不依赖 AVX2**，老 CPU 也能跑。
  Linux/macOS 使用 Tesseract（`BRAG_OCR_BACKEND=tesseract`）。
- **策略**：`BRAG_OCR_MODE=auto`（默认）只对没有文本层的页面 OCR；`always` 全部 OCR；`off` 关闭。
  一页可提取文本少于 `BRAG_OCR_MIN_CHARS`（默认 20 token）即视为无文本层。
- **缓存**：识别结果按「文档 SHA-1 + DPI」缓存在 `data/ocr_cache/*.json`，
  重建索引时不会重复识别（本机 93 页首次约 2 分钟，二次约 0 秒）。
- **清洗**：OCR 会把浏览器打印页眉（`9 / 27 / 24 , 5 : 08 PM`）、站点标题、URL 混进正文，
  `clean_ocr_text()` 会按行剔除，并把「壶 口 瀑 布」这类字间空格还原成「壶口瀑布」。
- **可见性**：`index` 报告、`/api/index` 响应与网页 UI 都会列出「未入库文件 + 原因」，
  UI 侧边栏用黄色 `未入库` 标注尚未进入知识库的资料。
- **检查**：`python -m bilingual_rag.cli check` 会显示 OCR 后端与语言；未安装时给出安装提示。

### 5.6 增量索引与索引进度

**只处理"需要更新"的文件**，其余文件直接跳过——不会重新分片、不会重新向量化、
不会重写已有向量。

判定依据（`engine.plan()` / `index` 共用同一套逻辑）：

| 状态 | 含义 | 处理动作 |
| --- | --- | --- |
| `new` | 清单里没有该文件 | 解析 → 分片 → 向量化 → 写入 |
| `changed` | SHA-1 与清单不一致 | 删除该文件旧分片 → 重新分片/向量化 → 写入 |
| `missing_chunks` | 清单有、但存储里查不到分片（写入被中断等） | 重建该文件（自愈） |
| `unchanged` | SHA-1 一致且分片存在 | **跳过**（0 次 embedding） |
| `no_text` | 无文本层且 OCR 不可用 | 跳过并在报告中列出原因 |

```bash
python -m bilingual_rag.cli index --dry-run     # 先看计划：哪些文件会处理
python -m bilingual_rag.cli index               # 执行增量索引
python -m bilingual_rag.cli index --files a.pdf b.md   # 只处理指定文件
python -m bilingual_rag.cli index --force       # 忽略清单，全部重新解析
python -m bilingual_rag.cli index --rebuild     # 清空索引后全量重建
```

`--dry-run` 输出示例（当前知识库已是最新时）：

```
增量索引计划（共 19 个文件，需处理 0 个）:
  [unchanged     ] 平遥古城-en.pdf  (已入库 7 块)
  [unchanged     ] 悬空寺-ch.pdf  (已入库 6 块)
  ...
所有文件均已是最新，无需重建。
```

每个文件处理完会**按 `source` 删除旧分片再写入新分片**，因此改动文件不会产生重复向量；
被删除的文件在整轮扫描后自动清理（`--no-prune` 可关闭）。全部结束后重建 BM25 索引并清空答案缓存。

**网页上的两个按钮**

| 按钮 | 触发 | 行为 |
| --- | --- | --- |
| **增量索引** | `POST /api/index {rebuild:false}` | 先请求 `/api/index/plan`；无变更时提示「所有 N 个文件均已是最新」；有变更时确认后只处理这些文件 |
| **重建索引** | `POST /api/index {rebuild:true}` | 清空后全量重新解析（换 embedding 模型、改 chunk 参数时用） |

两个按钮都走后台任务 + 进度条（`正在增量索引 3/19 · 佛光寺-ch.pdf · 已新增 128 个文本块`），
任务期间互相禁用；页面刷新会自动接管正在运行的任务。

**进度与并发控制**

- 网页「重建索引」现在是**后台任务**：接口立即返回，前端轮询进度，不会因长请求超时中断；
  页面刷新后会自动接管正在运行的任务。
- `GET /api/index/plan` 返回增量计划；`GET /api/index/status` 返回
  `state/running/current/total/current_file/chunks_added/progress/report`；
  `POST /api/index` 默认后台执行，加 `"wait": true` 则同步返回报告（脚本/测试用）。
- 同一时刻只允许一个索引任务（进程内 + 跨进程文件锁）：重复触发会得到
  `409 另一个进程正在建立索引`，不会像以前那样互相覆盖导致分片丢失。

### 5.5 接入 DeepSeek（deepseek-flash / V4.1-Flash）

DeepSeek 使用 OpenAI 兼容协议，本项目无需改代码，填写 `.env` 即可：

```dotenv
BRAG_LLM_PROVIDER=api
BRAG_LLM_BASE_URL=https://api.deepseek.com/v1
BRAG_LLM_MODEL=deepseek-flash          # = DeepSeek-V4.1-Flash-1017
BRAG_LLM_API_KEY=sk-xxxxxxxx           # https://platform.deepseek.com/api_keys
```

> **模型名说明**：DeepSeek 官方 API 的规范模型 id 是 **`deepseek-flash`**（即
> DeepSeek-V4.1-Flash-1017），旧名 `deepseek-v4-flash` 仍被接受并路由到同一模型。
> 如果你的 Key 属于**阿里云百炼托管的 DeepSeek**，则模型 id 为 `deepseek-v4.1-flash`，
> Base URL 用 `https://dashscope.aliyuncs.com/compatible-mode/v1`。

配置后自检（会请求 `/v1/models` 校验 Key 与模型名是否匹配）：

```bash
python -m bilingual_rag.cli check
python -m bilingual_rag.cli ask "云冈石窟有哪些主要洞窟？"
```

回答模式会从 `extractive` 变为 `llm`，并支持流式输出（网页 UI 与 `/api/ask/stream`）。
Key 为空或调用失败（如 401）时会自动退回抽取式回答并打印警告，不会中断服务；
`check` 会把 401 与模型名不匹配都列为待处理问题。

---

### 5.7 局域网访问（手机 / 其他电脑）+ 访问口令

默认只监听 `127.0.0.1`，其他设备访问不到。开放局域网需要三步：

1. **改监听地址**（[rag_config.yaml](rag_config.yaml)，已默认设为 `0.0.0.0`）：
   ```yaml
   api:
     host: 0.0.0.0      # 监听所有网卡；改回 127.0.0.1 即仅本机
     port: 8000
   ```
   也可用环境变量 `BRAG_API_HOST=0.0.0.0`，或命令行 `brag serve --host 0.0.0.0 --port 8000`。
2. **设置访问口令**（强烈建议；`auto` 模式下 token 非空即生效）：
   ```yaml
   api:
     auth: on                        # auto | on | off
     auth_token: "brag-ChangeMe"     # 换成你自己的口令，重启生效
   ```
   - `on`：所有 `/api/*` 都必须带口令；`auth_token` 为空会直接报配置错误；
   - `auto`（默认）：口令非空就开启，为空则关闭（兼容旧配置）；
   - `off`：即使配了口令也不校验。
3. **放行 Windows 防火墙**（首次需要管理员权限）：
   - 双击 **`允许局域网访问.cmd`**（自动请求 UAC，放行 TCP 8000）；
   - 或手工执行（管理员 cmd）：
     ```bat
     netsh advfirewall firewall add rule name="bilingual_rag TCP 8000" dir=in action=allow protocol=TCP localport=8000
     ```

启动后控制台会打印地址与口令状态（不会打印口令本身）：

```
local : http://127.0.0.1:8000/ui
LAN   : http://192.168.10.7:8000/ui   （局域网内其他设备用这个地址）
auth  : ON  (UI 首次访问需输入口令；接口用 X-API-Token / Bearer)
```

**网页**：首次打开会弹出「访问口令」对话框，输入后保存在浏览器 `localStorage`，
之后自动带上 `X-API-Token`；右上角锁形按钮可随时更换/清除口令。
口令错误时接口返回 `401`，页面会重新弹出对话框。

**接口**（curl / 其他程序）：

```bash
# 方式一：X-API-Token
curl http://127.0.0.1:8000/api/health -H "X-API-Token: brag-ChangeMe"
# 方式二：Bearer
curl http://127.0.0.1:8000/api/health -H "Authorization: Bearer brag-ChangeMe"
```

> 安全边界：`/ui`、`/docs`、`/openapi.json` 是静态/文档资源，不需要口令，但**不含数据**；
> 所有 `/api/*`（健康检查、统计、检索、问答、索引）都受口令保护。口令是共享密钥而非账号体系，
> 适合家庭/公司内网；不要在公网直接暴露（如需公网请上反向代理 + HTTPS）。
> 防火墙放行只影响入站端口，不会把服务暴露到公网（除非路由器做了端口转发）。

---

## 6. 检索与回答策略

1. **分片**：按文档语种选择分隔符；`RecursiveCharacterTextSplitter` 以 `token_count` 计量长度
   （汉字 1 个 = 1 token，英文单词 1 个 = 1 token），保证中英分片在模型上下文里体量相当；
   过短片段合并、重复片段丢弃、超长片段截断。
2. **查询扩展（query expansion）**：先用大模型把问题拆成多条子查询——多实体/聚合类问题
   （"七个老婆的先后顺序""这几份资料的差异"）会为每个实体生成一条检索式，并带上
   「初次 / 第一次 / 相识」等线索词。子查询会缓存，关闭用 `retrieval.query_expansion: false`。
3. **双路召回 + 多查询融合**：每个查询同时走 Chroma 向量检索与 BM25（`jieba` 搜索模式分词）；
   多查询结果用 RRF 融合去重（`score = Σ 1/(rrf_k + rank)`），再归一化。
4. **语种加权**：中文问题略偏爱中文片段，英文问题反之。
5. **MMR**：在候选集上做最大边际相关性重排，避免多条几乎相同的片段占满上下文。
6. **LLM 重排（rerank）**：把融合后的前 `rerank_candidates`（默认 20）条交给大模型做相关性判定，
   只保留真正能回答问题的 `top_k` 条；`retrieval.rerank: auto|llm|none` 可切换，
   无大模型时自动跳过。
7. **多跳汇总（agentic retrieval）**：识别到聚合类问题（"按顺序 / 分别 / 每个 / 列出 / 对比"
   等关键词）且已拆出多条子查询时，**为每个子问题单独取证**（`per_entity_k` 条），
   保证每个实体都有证据进入上下文；证据按子问题分组写进提示词，
   模型逐项提取后汇总排序，缺证据的子问题会标注"（未检索到）"。
   回答模式标记为 `llm_deep`（网页徽章显示"多跳汇总"）。
   开关：`retrieval.agentic_retrieval: auto|on|off`。
8. **语料时间线（timeline）**：顺序/首次类问题会额外从**原文**推导时间线——
   - 解析 `第N回` 回目，并按阅读顺序向后传播（回目只出现在章首，后续分片继承章号）；
   - 对每个实体（含 LLM 给出的**别名**，如 建宁→公主、苏荃→洪夫人、沐剑屏→小郡主）
     扫描其在语料中**首次出现**的位置，按「文件 → 页 → 分片」排序；
   - 领域限定：只在检索命中的书目内扫描，避免同名角色串到别的书（例如"曾柔"也出现在
     金庸其他作品里）；
   - 结果以"第X回 / 第Y页 + 引用编号"的时间线表格注入提示词，模型按它作答、逐项引用。
   开关：`retrieval.timeline_mode: auto|on|off`。
9. **邻居扩展**：命中片段连同前后各 1 个片段一起送入上下文，避免句子被切断。
9. **生成与引用**：提示词要求「用问题语言回答、每个结论标注 `[n]`、资料不足时明确说明」，
   并针对聚合类问题要求"跨片段汇总、按章节/页码定位"。
10. **兜底策略**：
    - `llm.grounded_only: true`（默认）→ 检索不到就明确拒答「资料不足」，不会编造；
    - `llm.grounded_only: false` → 用模型自身知识回答，并在开头标注「知识库中未检索到依据」；
    - 无 LLM 或调用失败（如余额不足 402、超时）→ 自动退化为抽取式回答，服务不中断。
11. **速度**：DeepSeek 的思考模式默认开启会显著拖慢回答（单次可达数分钟）。
    普通问答在 `llm.thinking: auto` 下关闭思考；**多跳汇总**会自动为本轮开启思考
    （更慢但跨片段归纳更强），想彻底关闭可设 `llm.thinking: off`。
    扩展/重排两个辅助调用始终关闭思考，并显式限制 `max_tokens`。

---

## 6.1 检索效果实测（1.8 万级语料）

语料：`input/` 下 55 个 PDF + 1 个 txt（金庸全集、旅游资料、健康档案、LLaMA 2 论文等），
共约 **18,000 个分片**。优化前后对同一个聚合型问题
「韦小宝的七个老婆，认识的先后顺序是什么」：

| 指标 | 优化前 | 优化后 |
| --- | --- | --- |
| 回答内容 | 一句话复述问题（"韦小宝的7位老婆，按认识的时间顺序来。"） | 引用 8 段原文，列出可确认的相识线索，并明确说明缺少哪些人/哪部分情节 |
| 证据覆盖 | 5 条不相关片段 | 方怡/沐剑屏早期页码、双儿自报姓名、建宁、苏荃等分散证据 |
| 端到端耗时 | 458 s（含 BM25 冷启动重建） | **32 s**（含 6 条子查询检索 + 重排） |
| 聚合模式 | 单轮 top-k | 自动切换**多跳汇总**：逐子问题取证 + 证据分组 + 缺失标注 |
| BM25 冷启动 | 每次重建 **782 s** | 缓存加载 **26 s**（且只在首次启动时发生） |
| 首次向量检索 | ~20 s（逐个解析 JSON 向量） | ~8 s（`.npy` 矩阵缓存） |

聚合类问题仍受限于"单轮 top-k 检索"：它能把相关证据找出来并如实说明缺口，
但要 100% 凑齐七个初遇场景，需要 `llm.thinking: on`、更大的 `top_k`/`expansion_count`，
或者把问题拆成多轮追问。单轮内不会编造答案。

### 6.2 语料时间线实测：韦小宝七位夫人的"相识"顺序

关键修正：**"出场/被提及早" ≠ "相识早"**。建宁公主作为"公主"在第 4 回就被提到，
但与韦小宝真正相识在第 21 回（苏荃之后、曾柔之前）；沐剑屏则是第 10 回以"小郡主"
身份先与韦小宝相遇，第 11 回才自报姓名。

判定规则（`timeline_mode: auto`）：

1. 从问题自动识别**主角**（"韦小宝"），从实体表中剔除；
2. **泛称标题不单独成实体**（公主 / 夫人 / 郡主…），避免"公主 第4回"这种伪早序；
3. 实体别名分两类：**专用称谓**（小郡主 / 洪夫人 / 绿衣女郎）与**泛称标题**（公主 / 夫人）；
   专用称谓参与主扫描，泛称仅兜底；
4. 同一别名被多个实体认领时（例如"小郡主"被误挂到建宁名下），按**与实体本名的共现次数**
   判归属，冲突无法判定则丢弃；
5. 短名被长名包含时去重（"剑屏" ⊂ "沐剑屏"）；时间线证据优先进入上下文，保证每条都能引用。

对《鹿鼎记》五册（2128 个分片）端到端实测（`mode=llm_deep`，38–51 s）：

| 顺序 | 人物 | 相识位置 |
| --- | --- | --- |
| 1 | 沐剑屏 | 第10回 · 卷一 p371（以"小郡主"身份相遇；第11回 p25 自报姓名） |
| 2 | 方怡 | 第11回 · 卷二 p25（同场，由沐剑屏引见） |
| 3 | 双儿 | 第17回 · 卷二 p251 |
| 4 | 苏荃 | 第20回 · 卷二 p366（"洪夫人"场景） |
| 5 | 建宁公主 | 第21回 · 卷三 p10（"公主"第4回已被提及，非相识） |
| 6 | 曾柔 | 第22回 · 卷三 p56 |
| 7 | 阿珂 | 第22回 · 卷三 p67（以"绿衣女郎"出现，名字后文才揭晓） |

模型输出（真实调用）：

> **沐剑屏 → 方怡 → 双儿 → 苏荃 → 建宁公主 → 曾柔 → 阿珂**
> 曾柔与阿珂同在第二十二回，按页码（p56 / p67）区分先后。

该结果与"沐剑屏第10回相识、建宁在苏荃之后曾柔之前"的判断一致。

### 6.3 《神雕侠侣》案例：为什么"郭芙最早"

同一套规则换成「和杨过认识的女孩子有哪些？按时间顺序」，端到端实测（28.8 s，8 条引用）：

```
郭芙(第2回 p60) → 小龙女(第4回 p145) → 陆无双(第8回 p290) → 程英(第8回 p296)
→ 耶律燕(第9回 p351) → 完颜萍(第10回 p355) → 公孙绿萼(第17回) → 郭襄(第21回)
```

本轮修掉的三个问题：

1. **作用域按"书"而不是按"文件"**：之前只在检索命中的卷里扫描，若第 1 卷没被召回，
   郭芙（第2回）这类早期相遇就被漏掉；现在会扩展到同一部书的所有卷
   （`sources_for_books`），同时仍不会串到别的书。
2. **主角兜底识别**：jieba 没把"杨过"标成人名时会退化为"问题里出现的实体名"，
   并把它从名单中剔除（之前杨过自己也会进时间线）。
3. **亲属/泛称标题**：`姑姑`、`姑娘`、`大小姐` 等加入泛称表——
   之前"姑姑"作为小龙女的别名，把她匹配到了《碧血剑》的对话里，时间线直接错书。

另有一个可选项：`retrieval.entity_discovery`（默认 `auto`）——当规划器给出的实体少于 3 个时，
用 jieba 人名标注从语料里补全候选，再让模型按问题筛选（例如只留女性）。
默认不开启全量发现，避免把 黄蓉/李莫愁/孙婆婆 这类"认识但非目标"的角色塞进时间线。

### 6.4 中文检索与作答规则（prompts.py）

原来的提示词以英文规则为主，只在例子里出现中文。现在把中文特有的处理抽成两组常量，
注入到所有相关提示词：

**中文检索规则（`ZH_RETRIEVAL_RULES`，用于查询扩展 / 重排 / 实体筛选）**

| 规则 | 解决的问题 |
| --- | --- |
| 关键词短语、空格分隔（「韦小宝 第一次 遇见 双儿」），不要整句 | 中文无空格，整句 BM25/向量都弱 |
| 同义扩展：老婆→妻子/夫人、招式→掌法/武功、章节→回目 | 用户用词与原文用词不一致 |
| 「姓+称谓」、化名/绰号、简称（降龙掌 = 降龙十八掌） | 人物/招式别名召回 |
| 中文数字：十八 = 18、第一百回 = 100 | 数量题、顺序题 |
| 「」“”『』内为专名，原样保留 | 招式名、书名、篇名 |
| 同名跨书先用书名限定 | 曾柔/杨过这类跨作品同名 |

**中文作答规则（`ZH_ANSWER_RULES`，用于 RAG / 深度汇总 / 模型知识兜底）**

- 简体中文作答（问题为繁体可用繁体），不中英夹杂；
- 书名用《》，回目写「第X回」，引用统一 `[n]`（兼容 `〔n〕`/`［n］`/`【n】` 解析）；
- 分点或表格，先结论后证据，同章同页写「并列」；
- 别名合并（小郡主 = 沐剑屏、洪夫人 = 苏荃），同一人不重复计数；
- 资料不足写「根据已检索到的资料无法回答」并说明缺什么。

此外新增查询归一化 `normalize_query()`（`text_utils.py`）：NFKC 全角转半角、
折叠空白、去掉结尾问号/句号，仅用于检索，不改动展示给用户的原始问题。

实测（同一批问题，加入中文规则后）：

| 问题 | 结果 |
| --- | --- |
| 降龙十八掌有哪些招式？ | `llm_enum`，**18 招全部列出且每条有引用**（93 s） |
| 韦小宝和他的七个老婆认识的先后顺序 | `llm_deep`，沐剑屏→方怡→双儿→苏荃→建宁→曾柔→阿珂，8 条引用（58 s） |

> 提示词改动只影响生成/扩展/重排的措辞，不改变检索结构与配置项。

### 6.5 列举类问题（"降龙十八掌有哪些招式"）

单轮 top-k 检索只能召回问到该词的少数几段，招式名却分散在多本书的许多章节里，
所以旧版只答出「亢龙有悔、神龙摆尾」两条。`retrieval.enumeration: auto` 启用**全量枚举**：

1. **全文扫描**：找出所有提到主题词的片段（不复用向量 top-k），按阅读顺序排列；
2. **分批抽取**：每 6 段一批让模型只做一件事——把招式/名称抽成 JSON 数组，去重合并；
3. **引号挖掘**：招式名在原著里常写成「一招“利涉大川”」，而所在段落未必再提"降龙十八掌"。
   因此再对全文做一次 `一招/两招/双掌/连发 + “X”` 的引号扫描，得到候选；
4. **标准名单对齐**：让模型给出该主题的标准完整名单（如降龙十八掌 18 式），
   再逐个回语料核对**引用位置**——有原文的出引用，没原文的明确标注"语料未收录"；
5. **按语料首现顺序**排序后交给生成提示词：语料可确认的逐条引用，
   其余标注"（语料未收录，无引文）"，绝不伪造引用。

实测（DeepSeek，`mode=llm_enum`，约 60 s）：**18 招全部列出且每条都有引用**，
包括《射雕》里的 双龙取水、鱼跃于渊、时乘六龙、密云不雨、损则有孚、履霜冰至、羝羊触藩：

| 招式 | 引用 | 招式 | 引用 |
| --- | --- | --- | --- |
| 亢龙有悔 | [3][7][14] | 双龙取水 | [9] |
| 飞龙在天 | [3][44] | 鱼跃于渊 | [10] |
| 见龙在田 | [8][11][43] | 时乘六龙 | [11] |
| 鸿渐于陆 | [5][41] | 密云不雨 | [11] |
| 潜龙勿用 | [4] | 损则有孚 | [11] |
| 利涉大川 | [5][27] | 龙战于野 | [3][22] |
| 突如其来 | [25] | 履霜冰至 | [12] |
| 震惊百里 | [6] | 羝羊触藩 | [13] |
| 或跃在渊 | [7] | 神龙摆尾 | [8][33][45] |

```yaml
retrieval:
  enumeration: auto        # auto | on | off
  enum_scan_limit: 120     # 主题词最多扫描多少片段
  enum_max_batches: 8      # 抽取批次上限（每批 6 段）
```

> 注意：语料本身只明确写出其中约一半招式名，其余属于改编/维基的通行说法；
> 回答会把"有引文"和"无引文"分开标注，避免把模型知识冒充成原文。

### 6.6 "正式相识"口径开关：`timeline_meeting`

`retrieval.timeline_meeting` 控制时间线如何判定"认识"：

| 取值 | 判定 | 适用 |
| --- | --- | --- |
| `introduced`（默认） | 名字（或专用别名）必须在**介绍/自报姓名/开口说话**的语境里出现：`我叫…`、`这是…`、`她叫…`、`名叫…`，或名字后紧跟 `道/说/问/笑道` 等说话提示；找不到才退回普通提到 | "相识/认识"类问题 |
| `mention` | 名字与主角同场出现即计入 | "出场顺序/首次出现"类问题 |

实测对比（离线扫描，同一实体表）：

| 作品 | `mention` | `introduced` |
| --- | --- | --- |
| 神雕侠侣 | 郭芙(2) → 小龙女(4) → 陆无双(8) → 程英(8) → 耶律燕(9) → 完颜萍(10) → 公孙绿萼(17) → 郭襄(21) | 郭芙(2) → 小龙女(5) → 陆无双(8) → 耶律燕(9) → 完颜萍(10) → **程英(15)** → 公孙绿萼(17) → 郭襄(21) |
| 鹿鼎记 | 沐剑屏(10) → 方怡(11) → 双儿(17) → 苏荃(20) → 建宁(21) → 曾柔(22) → 阿珂(22) | 与 `mention` 完全一致 |

`introduced` 把程英从第 8 回推到第 15 回（陆无双正式介绍"她是我表姊程英"、杨过作揖称"程姑娘"），
与"…耶律燕 → 完颜萍 → 程英 → 公孙绿萼…"的读感一致；`mention` 则按第 8 回同场计入。
两种口径都保留，按问题类型切换即可：

```yaml
retrieval:
  timeline_meeting: introduced   # introduced | mention
```

> 补充：`retrieval.entity_discovery` 默认 `auto`（仅当规划器给出 <3 个实体时才补全）。
> 设为 `on` 会用 jieba 人名标注 + "名字+道："说话模式从整本书补全名单，再让模型筛选，
> 能补上规划器漏掉的 耶律燕/完颜萍，但**单次扫描约需数分钟**，且可能带入 洪凌波 这类次要角色，
> 建议离线预处理或对准确性要求高时再用。

---

## 7. 评估

```bash
python -m bilingual_rag.cli eval                       # 指标表
python -m bilingual_rag.cli eval --json data/eval.json  # 保存明细
python -m bilingual_rag.cli eval --retrieval-only       # 只评检索
```

问题集 `eval/questions.jsonl` 覆盖前两份 PDF 的事实型问题（中文 7 条、英文 6 条、跨语言 2 条）；
当前知识库已扩展到 **55 个 PDF / 约 1.8 万个分片**（其中 93 页为 OCR 文本），问题集未变，
因此这也是一份"语料变多后老问题是否还能召回"的回归基线。
本机（离线 hash 向量 + 抽取式回答，chunk=600/overlap=100，top_k=5）实测：

| 指标 | 同语种（13 条） | 跨语言（2 条） |
| --- | --- | --- |
| hit@5 | 1.000 | 0.000 |
| recall@5 | 1.000 | 0.500 |
| page hit@5 | 1.000 | 0.000 |
| MRR | 0.881 | 0.000 |
| 上下文关键词覆盖 | 0.814 | 0.500 |
| 答案关键词覆盖 | 0.609 | 0.000 |
| 引用准确率 | 1.000 | 0.167 |

说明：
- 跨语言用例（中文问英文文档等）依赖**语义向量**，离线哈希向量只能做词面匹配；
  语料从 2 份扩到 18 份后跨语言命中降到 0，属预期。切换
  `BRAG_EMBED_PROVIDER=api` + `bge-m3` / `text-embedding-v4` 后应显著提升。
- 「答案关键词覆盖」偏低是因为没有配置 LLM，抽取式回答只摘录原句；接入 DeepSeek 后由模型归纳，
  该指标会上升，而上下文覆盖（0.814）更能反映检索质量。

---

## 8. 测试

```bash
python -m unittest discover -s tests -t . -v    # 107 个用例
```

覆盖：配置加载与优先级、文本清洗与语种识别、OCR 噪声清洗、分片、BM25、引擎端到端
（增量索引 / 过滤 / 缓存 / 流式 / 进度事件）、REST API（含后台索引任务），以及
**用本地模拟 OpenAI 服务验证 `api` 向量化与 `api` 大模型两条链路**（含流式输出与追问改写）。
全部离线运行，不需要网络与 API Key。

---

## 9. 常见问题（FAQ）

**Q0. `pip install -r requirements.txt` 失败，或 `serve` 报 `ModuleNotFoundError: No module named 'langchain_core'`？**
说明用错了 Python 解释器：本机默认 `python` 是 **3.15**，而 chromadb 的编译依赖
（`onnxruntime`、`tokenizers` 等）只提供到 **cp314** 的 Windows 轮子，3.15 上装不上，
依赖都装进了 `.venv`（CPython 3.12）。两种正确用法：

```bash
# 方式一：显式用 venv 的解释器
.venv\Scripts\python.exe -m bilingual_rag.cli serve

# 方式二：用项目自带启动器（自动定位 .venv）
run.cmd serve            # Windows
./run.sh serve           # macOS / Linux

# 方式三：直接用装进 .venv 的 brag 命令（需先激活 venv）
brag serve

# 方式四：Windows 双击“启动服务.cmd”
```

如果 `.venv` 不存在，先建环境（Python 3.11–3.13）：

```powershell
py -3.12 -m venv .venv                      # 或用 uv: uv venv .venv --python 3.12
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Q1. Windows 上运行报 `exit code 3221225477` / `0xC0000005` 崩溃？**
chromadb 1.x 的 HNSW 核心是预编译 Rust 扩展，部分较老的 x86-64 CPU（如 Sandy Bridge）
无法执行（`0xC0000005` = 访问违例，通常是预编译二进制要求 AVX2 等指令集，而该 CPU 不支持）。
程序启动时会用子进程探测，一旦确认不可用会自动切换到内置 numpy 向量库；
探测结果缓存在 `data/chroma_probe.json`（按 chromadb 版本 + 解释器签名），
**首次发现打印 WARNING，之后启动降为 INFO**，不会每次刷警告。

彻底避免探测与日志：把向量库固定为本地 numpy 存储：

```yaml
# rag_config.yaml
collection:
  backend: local        # auto | chroma | local
```

或用环境变量 `BRAG_VECTOR_BACKEND=local`（优先级高于 YAML）。
`local` 与 `chroma` 功能一致（同样支持 `$in` 过滤、增量索引），只是超大数据集（>10 万片段）
时暴力检索不如 HNSW；本项目 2 万多片段完全够用。

如果想重新探测 chromadb（例如换了机器/升级了 chromadb），删除 `data/chroma_probe.json`
并把 `collection.backend` 改回 `auto` 即可。也可以手动运行：

```powershell
.venv\Scripts\brag.exe check     # 显示 vector backend: local (forced by config)
```

**Q2. 控制台中文乱码，或日志里出现 `[32mINFO[0m` 这种方括号乱码？**
后者是 **ANSI 颜色控制码**被旧版 Windows 控制台当成普通字符显示。项目已默认关闭颜色
（`BRAG_LOG_COLORS=0`），并会把 uvicorn 的彩色日志一并关掉；只有在 Windows Terminal /
VS Code 终端里才建议设置 `BRAG_LOG_COLORS=1`。

中文乱码则与编码有关：交互式控制台保持系统编码（GBK 显示中文正常，遇到生僻符号用 `?` 兜底），
仅当输出被重定向到文件/管道时才切换为 UTF-8。若仍有问题，可设置 `PYTHONUTF8=1` 并执行
`chcp 65001`，或改用 Windows Terminal。双击 `启动服务.cmd` 已自动处理这两件事。

**Q3. 更换了向量模型后报错？**
索引与向量模型绑定。执行 `python -m bilingual_rag.cli index --rebuild` 重建。

**Q4. 完全没有网络能用吗？**
可以。`hash` 向量 + `llm_provider=none` 是纯离线路径（`pip install` 阶段除外）。

**Q5. 想换成别的向量库？**
实现 `store.py` 中 `ChromaStore` 的方法集（`add_documents/delete_where/get_all/
similarity_search/similarity_search_by_vector/get_embeddings/count/reset/manifest/meta`），
再在 `vectorstore.open_store()` 中注册即可，检索层无需改动。

**Q6. 资料是扫描版 PDF（图片）？**
已内置 OCR：`pip install -r requirements-ocr.txt` 后重新 `index` 即可，详见 5.4 节。
Windows 使用系统自带 OCR（无需装 Tesseract）；`index` 报告与网页 UI 会列出仍未入库的文件及原因。

**Q7. 改了 `rag_config.yaml` 但没生效？**
优先级是「命令行 > 环境变量/.env > YAML」——先检查 `.env` 里是否有同名 `BRAG_*` 覆盖了 YAML
（`brag config` 会列出「值来自 file / env / cli」）。另外 Web 服务只在启动时读取配置，改完需重启；
CLI 每次调用都会重新读取。字段拼错不会静默失败，`brag config` / `brag check` 会打印 warning。

**Q8. 聚合类问题（如"某人的七个老婆按认识顺序"）回答不完整？**
这类问题需要把分散在几十万字、多个文件里的证据凑齐，项目会自动切换到**多跳汇总**模式
（`retrieval.agentic_retrieval: auto`，网页徽章显示"多跳汇总"）：逐子问题取证、分组标注，
缺失项会明确写成"（未检索到）"。仍不理想时可以：

1. 加大召回：`retrieval.top_k: 10~15`、`retrieval.rerank_candidates: 30`；
2. 让扩展更狠：`retrieval.expansion_count: 8~10`（每个实体一条子查询）；
3. 每个实体多留证据：`retrieval.per_entity_k: 3`；
4. 确认资料真的在库里：`brag search "关键人物名" -k 5`，`brag config` 看 `input_dir`；
5. 若只想要模型自身知识：`llm.grounded_only: false`，回答会带「知识库中未检索到依据」标注。

默认配置下，回答会明确列出"已找到什么 / 缺少什么"，而不是给一个看似完整的错误答案。
注意：多跳汇总会启用 DeepSeek 思考模式，单次可能较慢；网络/余额异常时自动退回抽取式回答。

**Q9. 网页里选了文件，引用来源里却出现别的文件？**
已在 2026-12 修复，原因有两个：

1. **枚举模式误触发**：旧规则里任何"…有哪些"都会被当成"全量枚举"，而枚举扫描最初
   忽略了文件过滤，会扫全库（所以"阿飞的朋友有哪些"会带出无关文件）。现在只有
   「招式/名称/成员/名单/清单/列出/列举」这类真正需要清点的题才走枚举，
   且枚举扫描改为在筛选后的集合内进行（`store.get_all(where=...)`）；
2. **只输入过滤词、没有勾选文件**：输入框只是"过滤列表"，**不勾选 = 仍是全部文件**。
   现在面板会提示"未勾选文件时检索全部文件；点「全选匹配」只查匹配项"。

另外后端加了一道兜底 `_clamp_chunks()`：无论检索、时间线证据、邻居扩展还是枚举扫描
产生什么片段，最终都会再按 `source` 过滤一次，**引用和上下文不可能越出所选文件**。
时间线证据的书卷扩展（`sources_for_books`）也会与筛选集合求交，不会把同书的未选分卷带回来。

---

## 10. 已知限制

- 离线哈希向量不具备跨语言语义能力，跨语言问答需切换 `api`/`local` 向量模型；
- 聚合类问题（跨几十万字汇总、排序）依赖查询扩展 + 重排 + 深度思考，默认仍可能只答出一部分，
  且单次延迟可达数十秒到数分钟（DeepSeek 思考模式）；
- 语料超过数万分片时，首次 BM25 构建需要几分钟（结果缓存在 `data/bm25-*.pkl`，之后秒级加载）；
- 抽取式回答只是原文摘录，适合验证检索，不适合作为最终问答质量；
- OCR 识别率取决于原图清晰度（本仓库的截图式 PDF 存在个别错字，如「吉甚」应为「吉县」），
  但它不影响检索召回，配置 LLM 后由模型归纳可缓解；
- 分片以字符/词为计量单位，未接入具体模型的 tokenizer（避免额外依赖），
  实际 token 数约为估算值的 0.7–1.3 倍；
- 索引任务为单机单进程内排队（跨进程用文件锁互斥）；水平扩展需换成独立向量库服务。

---

## 11. English quick start

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env          # optional; zero-config works out of the box
python -m bilingual_rag.cli index
python -m bilingual_rag.cli ask "How many parameters do the released Llama 2 models have?"
python -m bilingual_rag.cli serve      # http://127.0.0.1:8000/ui
```

- **One config file**: `rag_config.yaml` holds vector store, chunking, embeddings, retrieval,
  OCR and API settings; `.env` keeps secrets and machine overrides. Precedence:
  CLI > env/.env > YAML > defaults. Inspect with `brag config`.
- **Bilingual by design**: language-aware chunking, BM25 with jieba segmentation,
  language-aware reranking, answers in the question's language with `[n]` citations.
- **Zero-config mode** uses offline hashed embeddings and extractive answers.
  Point `embedding` / `llm` in the YAML (or `BRAG_EMBED_*` / `BRAG_LLM_*`) at any
  OpenAI-compatible endpoint for semantic retrieval and LLM-generated answers.
- **Hybrid retrieval**: dense (Chroma) + sparse (BM25), RRF fusion, MMR, neighbour expansion.
- **Incremental indexing**, SHA-1 manifest, automatic stale-chunk pruning, answer caching.
- **Tests**: `python -m unittest discover -s tests -v` (offline, no API key).
