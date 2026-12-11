# bilingual_rag RAG 全流程脑图

![RAG 全流程脑图](rag_flow_mindmap.png)

> 图片由 `docs/build_rag_mindmap.py` 生成（Pillow，无需额外依赖）。
> 重新生成：`.venv\Scripts\python.exe docs\build_rag_mindmap.py`

---

## 1. 配置优先级：`bilingual_rag/config.py` 与 `rag_config.yaml`

**结论：`rag_config.yaml` 的优先级更高。**

`bilingual_rag/config.py` 不是"配置文件"，而是**配置的代码层**：它定义了 `Settings` 数据类
（带默认值）、YAML/环境变量的映射表、合并顺序和校验规则。`rag_config.yaml` 是外部配置文件，
其值会覆盖 `Settings` 里的默认值。

### 1.1 完整优先级（从高到低）

| 优先级 | 来源 | 示例 | 说明 |
| --- | --- | --- | --- |
| 1 | **显式关键字参数 / CLI 覆盖** | `Settings.from_env(top_k=5)`；`brag ask -k 5`、`--llm-provider api`、`--config other.yaml` | `from_env(**overrides)` 最后合并，最高 |
| 2 | **真实环境变量** | `BRAG_TOP_K=5`、`BRAG_VECTOR_BACKEND=local` | 进程环境变量 |
| 3 | **`.env` 文件** | `.env` 里的 `BRAG_LLM_API_KEY=sk-...` | `load_dotenv(override=False)`：不覆盖已存在的真实环境变量，所以它低于第 2 级 |
| 4 | **`rag_config.yaml`** | `retrieval.top_k: 10`、`collection.backend: local` | 覆盖代码默认值 |
| 5 | **`bilingual_rag/config.py` 数据类默认值** | `top_k: int = 10`、`api_host: str = "127.0.0.1"` | 最低，仅在前面都没提供时生效 |

合并代码（`config.py::from_env`）：

```python
merged.update(config_values)   # 4. rag_config.yaml
merged.update(env_values)      # 2/3. 环境变量（.env 已加载进环境）
merged.update(overrides)       # 1. 显式参数 / CLI
settings = cls(**merged)       # 5. 数据类默认值兜底
```

### 1.2 配置文件本身的查找顺序

`--config` 参数 > `BRAG_CONFIG` 环境变量 > 项目根目录的 `rag_config.yaml`。
YAML 里支持 `${VAR}` / `${VAR:-default}` 占位符（从环境变量展开，适合放密钥）。

### 1.3 验证方式

```powershell
.venv\Scripts\brag.exe config    # 显示最终生效值 + config file 路径
.venv\Scripts\brag.exe check     # 显示配置摘要、后端、LLM、OCR、鉴权状态
```

> 注意：直接用 `Settings(...)` 构造（测试/脚本）时**不会**读取 YAML/环境变量，
> 未传的字段一律用代码默认值；需要外部配置时请用 `Settings.from_env()`。

---

## 2. 每个程序在流程中的位置与作用

### 阶段 A：启动与配置

| 模块 / 文件 | 作用 |
| --- | --- |
| `run.cmd` / `启动服务.cmd` | Windows 一键启动：固定 `.venv`、UTF-8、打开浏览器、调用 `brag serve` |
| `允许局域网访问.cmd` | 以管理员权限放行 Windows 防火墙 TCP 8000 |
| `bilingual_rag/__main__.py` | `python -m bilingual_rag` 入口 |
| `bilingual_rag/cli.py` | 子命令入口：`index/search/ask/chat/stats/check/config/eval/serve/reset` |
| `bilingual_rag/config.py` | `Settings`：默认值、YAML/环境变量合并、校验；`describe()` 输出最终配置 |
| `rag_config.yaml` | 结构化配置：路径、分块、向量库、嵌入、LLM、检索、OCR、API、日志 |
| `.env` | 密钥与机器差异（优先级高于 YAML） |
| `bilingual_rag/logging_utils.py` / `console.py` | 日志格式、UTF-8 输出、ANSI 颜色开关 |

### 阶段 B：文档入库（离线索引）

| 模块 | 作用 |
| --- | --- |
| `bilingual_rag/loaders.py` | 扫描 `input/`，解析 PDF/TXT/MD/DOCX；生成 `manifest.json` 文件指纹；无文本层时调用 OCR |
| `bilingual_rag/ocr.py` | 扫描版 PDF 的 Windows OCR（`winsdk`）或 Tesseract，结果缓存 `data/ocr_cache` |
| `bilingual_rag/text_utils.py` | 文本清洗、语言识别（zh/en/mixed）、jieba 分词、token 计数 |
| `bilingual_rag/chunking.py` | 中英双语分片：按语种选分隔符，过短合并、重复丢弃、超长截断 |
| `bilingual_rag/embeddings.py` | 向量模型：`hash`（离线）/ OpenAI 兼容 API / 本地模型 |
| `bilingual_rag/vectorstore.py` | 向量库工厂：探测 chromadb，不可用时回退本地 numpy 存储 |
| `bilingual_rag/store.py` | Chroma 封装：集合创建、维度/模型校验、增删查 |
| `bilingual_rag/local_store.py` | 本地回退实现：JSONL + `.npy` 向量矩阵缓存，支持 `where` 过滤 |
| `bilingual_rag/locking.py` | 跨进程文件锁，避免并发重建索引丢数据 |
| `data/manifest.json` | 每个文件的指纹( SHA-1/大小/分片数)，索引清单(用于增量索引) |
| `data/bm25-bilingual_docs.pkl` | BM25 分词缓存（gzip），避免每次启动重新分词 |
| `data/chroma_probe.json` | chromadb 可用性探测结论缓存 |
| `bilingual_rag/engine.py::index()` | 编排：解析 → 分片 → 向量化 → 写库 → 重建 BM25 → 更新 manifest |

### 阶段 C：检索（在线查询）

| 模块 | 作用 |
| --- | --- |
| `bilingual_rag/engine.py` | `RagEngine`：`search/ask/stream_answer`；决定走普通 / 多跳汇总 / 全量枚举；上下文预算、引用、拒答 |
| `bilingual_rag/retrieval/hybrid.py` | 混合检索：稠密向量 + BM25，RRF 融合、语种加权、MMR、邻居扩展 |
| `bilingual_rag/retrieval/bm25.py` | BM25 索引与搜索（jieba `cut_for_search` 分词），gzip 缓存 |
| `bilingual_rag/filters.py` | `where` 过滤（`source`/`lang`/`$in`/`$and`/`$or`），含 `sources_in_where` 兜底 |
| `bilingual_rag/prompts.py` | 查询扩展、LLM 重排、多跳汇总、枚举、中文规则等提示词 |
| `bilingual_rag/timeline.py` | 顺序/首次类问题：回目传播、首次同场、别名冲突归属 |
| `bilingual_rag/enumerate.py` | 列举类问题：全量扫描 + 引号挖掘 + 标准名单对齐 |
| `bilingual_rag/llm.py` | 构建 `ChatOpenAI`、思考模式开关、模型探测 |

### 阶段 D：生成与服务

| 模块 / 文件 | 作用 |
| --- | --- |
| `bilingual_rag/engine.py::_generate*` | 组装提示词 → 调模型 → 解析引用 → 无证据时拒答或模型知识兜底 |
| `bilingual_rag/api.py` | FastAPI：`/api/health|stats|search|ask|ask/stream|index|index/status|index/plan`；后台索引任务；访问口令校验 |
| `bilingual_rag/static/index.html` | 网页 UI：问答、流式输出、引用、文件多选/模糊筛选、口令对话框 |
| `bilingual_rag/evaluation.py` | `brag eval` 检索质量评测（命中率/引用覆盖等） |
| `requirements.txt` / `requirements-ocr.txt` | 依赖锁定（含 PyYAML、orjson、OCR 可选依赖） |
| `tests/` | 单元/接口测试（config、engine、retrieval、timeline、enumerate、api、auth…） |

---

## 3. 一次问答的数据流

```
cli ask / POST /api/ask / UI 输入
        │
        ▼
  config.py  ── 读取 rag_config.yaml + .env + CLI 覆盖 → Settings
        │
        ▼
  engine.ask()
     ├─ 指代消解（多轮时）→ prompts.CONDENSE
     ├─ 查询扩展 / 实体识别（prompts.EXPANSION）
     ├─ 选择模式：普通检索 | 多跳汇总(agentic) | 全量枚举(enumerate)
     │        ├─ hybrid.retrieve：dense(store/local_store) + bm25 → RRF → MMR → 邻居
     │        ├─ filters：source/lang/文件多选 $in 过滤
     │        ├─ timeline：顺序题补充「第X回 + 首次同场」证据
     │        └─ enumerate：扫描 + 抽取 + 标准名单对齐
     ├─ LLM 重排（prompts.RERANK）
     ├─ select_context_chunks：按字符预算拼上下文
     ├─ 生成：prompts.SYSTEM / DEEP / ENUM + llm.chat
     └─ 引用解析 [n]、证据不足拒答、模型知识兜底
        │
        ▼
  Answer(text, citations, contexts, mode, timings) → CLI / JSON / SSE → UI
```

索引侧（`brag index` / `POST /api/index` / 启动时自愈）：

```
loaders（PDF/TXT/MD）→ ocr（扫描件）→ text_utils（清洗/语言）
   → chunking（双语分片）→ embeddings（向量化）
   → vectorstore（chroma 或 local_store）→ bm25 缓存
   → manifest.json（指纹，供下次增量判断）
```

---

## 4. Mermaid 脑图（可编辑版）

```mermaid
mindmap
  root((bilingual_rag<br/>RAG 全流程))
    ① 入口与交互
      cli.py — index/ask/chat/serve
      __main__.py — python -m 入口
      static/index.html — 网页 UI
      启动服务.cmd / run.cmd — 一键启动
      允许局域网访问.cmd — 防火墙
    ② 配置优先级
      config.py — Settings 合并/校验
      rag_config.yaml — 结构化配置
      .env — 密钥/机器差异
      优先级 — CLI > 环境 > YAML > 代码默认
    ③ 文档入库
      loaders.py — 解析 + 清单
      ocr.py — 扫描 PDF OCR
      chunking.py — 双语分片
      text_utils.py — 清洗/分词
      locking.py — 索引文件锁
    ④ 向量与存储
      embeddings.py — hash/API/本地
      vectorstore.py — 后端选择
      store.py — Chroma 封装
      local_store.py — numpy 回退
      manifest.json — 文件指纹
    ⑤ 检索编排
      engine.py — RagEngine
      retrieval/hybrid.py — 融合/MMR
      retrieval/bm25.py — BM25
      filters.py — where 过滤
    ⑥ 检索增强
      prompts.py — 扩展/重排
      timeline.py — 顺序题
      enumerate.py — 枚举题
      filters.py — 文件筛选兜底
    ⑦ 生成回答
      llm.py — 模型构建
      engine.ask/stream — 预算/引用
      prompts.SYSTEM — 中文作答规范
      engine._generate — 拒答/兜底
    ⑧ 服务与运维
      api.py — FastAPI + token
      cli.py — stats/check/eval
      evaluation.py — 评测
      logging_utils.py — 日志
```
