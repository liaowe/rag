"""Generate docs/rag_flow_mindmap.png (mind map of the RAG pipeline).

Pure Pillow: no extra dependency.  Re-run after changing the module list:

    .venv\\Scripts\\python.exe docs/build_rag_mindmap.py
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 2600, 2000
BG = (247, 248, 251)
TEXT = (32, 38, 48)
MUTED = (95, 105, 120)
ROOT_FILL = (47, 59, 82)

FONT_DIR = Path("C:/Windows/Fonts")
REG = FONT_DIR / "msyh.ttc"
BOLD = FONT_DIR / "msyhbd.ttc"

BRANCHES = [
    {
        "title": "① 入口与交互",
        "color": (224, 122, 95),
        "side": "left",
        "leaves": [
            "cli.py — index/ask/chat/serve 等命令入口",
            "__main__.py — python -m bilingual_rag 入口",
            "static/index.html — 网页 UI（本地/局域网）",
            "启动服务.cmd / run.cmd — 一键启动 .venv",
            "允许局域网访问.cmd — 防火墙放行 8000",
        ],
    },
    {
        "title": "② 配置优先级",
        "color": (61, 139, 253),
        "side": "left",
        "leaves": [
            "config.py — Settings：合并 / 校验 / 默认值",
            "rag_config.yaml — 分块/检索/模型/API 配置",
            ".env — 密钥与机器差异（覆盖 YAML）",
            "优先级 — CLI > 环境 > YAML > 代码默认",
        ],
    },
    {
        "title": "③ 文档入库",
        "color": (42, 157, 143),
        "side": "left",
        "leaves": [
            "loaders.py — PDF/TXT/MD 解析 + 清单",
            "ocr.py — 扫描 PDF 的 Windows OCR",
            "chunking.py — 中英双语分片（token 计）",
            "text_utils.py — 清洗 / 语言 / jieba 分词",
            "locking.py — 跨进程索引文件锁",
        ],
    },
    {
        "title": "④ 向量与存储",
        "color": (142, 108, 207),
        "side": "left",
        "leaves": [
            "embeddings.py — hash / OpenAI / 本地向量",
            "vectorstore.py — chroma 探测与后端选择",
            "store.py — Chroma 集合 / 维度校验",
            "local_store.py — numpy 回退（.npy/.jsonl）",
            "manifest.json — 文件指纹与索引清单",
        ],
    },
    {
        "title": "⑤ 检索编排",
        "color": (209, 73, 91),
        "side": "right",
        "leaves": [
            "engine.py — RagEngine：索引/检索/问答编排",
            "retrieval/hybrid.py — 稠密+BM25 融合/MMR/邻居",
            "retrieval/bm25.py — jieba BM25 + gzip 缓存",
            "filters.py — where 过滤（source $in / lang）",
        ],
    },
    {
        "title": "⑥ 检索增强",
        "color": (224, 159, 62),
        "side": "right",
        "leaves": [
            "prompts.py — 扩展 / 重排 / 汇总提示词",
            "timeline.py — 章节回传 + 首次同场（顺序题）",
            "enumerate.py — 全量枚举（招式 / 名单）",
            "filters.py — 文件筛选兜底（引用不越界）",
        ],
    },
    {
        "title": "⑦ 生成回答",
        "color": (47, 133, 90),
        "side": "right",
        "leaves": [
            "llm.py — ChatOpenAI 构建 / 思考开关",
            "engine.ask/stream — 上下文预算/引用/拒答",
            "prompts.SYSTEM — 中文作答与引用规范",
            "engine._generate — 无证据拒答 / 知识兜底",
        ],
    },
    {
        "title": "⑧ 服务与运维",
        "color": (74, 85, 104),
        "side": "right",
        "leaves": [
            "api.py — FastAPI 路由 / 后台索引 / token",
            "cli.py — stats/check/config/eval 运维",
            "evaluation.py — 检索质量评测（brag eval）",
            "logging_utils.py / console.py — 日志与编码",
        ],
    },
]


def load_font(path: Path, size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(str(path), size)
    except OSError:  # pragma: no cover - non-Windows
        return ImageFont.load_default()


def mix(color, ratio: float):
    """Blend a colour towards white (ratio 0..1 = whiteness)."""
    return tuple(int(channel + (255 - channel) * ratio) for channel in color)


def rounded(draw, box, radius, fill, outline, width=2):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def bezier(draw, start, end, color, width=3):
    (x1, y1), (x2, y2) = start, end
    midx = (x1 + x2) / 2
    points = []
    for step in range(31):
        t = step / 30
        x = (1 - t) ** 2 * x1 + 2 * (1 - t) * t * midx + t ** 2 * x2
        y = (1 - t) ** 2 * y1 + 2 * (1 - t) * t * ((y1 + y2) / 2) + t ** 2 * y2
        points.append((x, y))
    draw.line(points, fill=color, width=width, joint="curve")


def main() -> None:
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(image)

    root_font = load_font(BOLD, 40)
    branch_font = load_font(BOLD, 27)
    leaf_font = load_font(REG, 20)
    legend_font = load_font(REG, 19)

    root_w, root_h = 360, 120
    root_cx, root_cy = WIDTH // 2, HEIGHT // 2
    root_box = (
        root_cx - root_w // 2,
        root_cy - root_h // 2,
        root_cx + root_w // 2,
        root_cy + root_h // 2,
    )

    branch_w, branch_h = 250, 64
    leaf_w, leaf_h = 580, 52
    branch_ys = {
        "left": [240, 720, 1230, 1720],
        "right": [240, 720, 1230, 1720],
    }
    used = {"left": 0, "right": 0}

    left_x = 880          # branch box left edge (left side)
    right_x = WIDTH - 880 - branch_w
    leaf_left_x = 250
    leaf_right_x = WIDTH - 250 - leaf_w

    for branch in BRANCHES:
        side = branch["side"]
        by = branch_ys[side][used[side]]
        used[side] += 1
        color = branch["color"]
        if side == "left":
            bbox = (left_x, by - branch_h // 2, left_x + branch_w, by + branch_h // 2)
            root_edge = (root_box[0], root_cy)
            branch_edge = (bbox[2], by)
            leaf_x = leaf_left_x
            leaf_edge_from = (bbox[0], by)
        else:
            bbox = (right_x, by - branch_h // 2, right_x + branch_w, by + branch_h // 2)
            root_edge = (root_box[2], root_cy)
            branch_edge = (bbox[0], by)
            leaf_x = leaf_right_x
            leaf_edge_from = (bbox[2], by)

        bezier(draw, root_edge, branch_edge, mix(color, 0.45), width=4)

        leaves = branch["leaves"]
        spacing = 76
        top = by - (len(leaves) - 1) * spacing / 2
        for index, text in enumerate(leaves):
            ly = top + index * spacing
            lbox = (leaf_x, ly - leaf_h // 2, leaf_x + leaf_w, ly + leaf_h // 2)
            if side == "left":
                attach = (lbox[2], ly)
            else:
                attach = (lbox[0], ly)
            bezier(draw, leaf_edge_from, attach, mix(color, 0.55), width=2)
            rounded(draw, lbox, 12, mix(color, 0.9), mix(color, 0.55), width=2)
            draw.text((lbox[0] + 14, ly), text, font=leaf_font, fill=TEXT, anchor="lm")

        rounded(draw, bbox, 14, mix(color, 0.22), color, width=3)
        draw.text(((bbox[0] + bbox[2]) / 2, by), branch["title"],
                  font=branch_font, fill=(255, 255, 255), anchor="mm")

    rounded(draw, root_box, 22, ROOT_FILL, ROOT_FILL, width=0)
    draw.multiline_text(
        (root_cx, root_cy),
        "bilingual_rag\nRAG 全流程",
        font=root_font,
        fill=(255, 255, 255),
        anchor="mm",
        align="center",
        spacing=8,
    )

    draw.text(
        (WIDTH // 2, HEIGHT - 42),
        "数据流：文档 → 分片/向量化 → 索引 → 检索（稠密+BM25+增强） → 生成（引用/拒答） → API/UI；"
        "  config.py + rag_config.yaml + .env 为所有环节提供参数",
        font=legend_font,
        fill=MUTED,
        anchor="mm",
    )

    out = Path(__file__).with_name("rag_flow_mindmap.png")
    image.save(out)
    print(f"wrote {out} ({image.width}x{image.height})")


if __name__ == "__main__":
    main()
