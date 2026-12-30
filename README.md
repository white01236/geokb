# GeoKB · 个人知识库智能体（遥感 × CV）

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)
![numpy](https://img.shields.io/badge/numpy-required-blue)
![License: MIT](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/status-在研原型-orange)

> [在线入口：geokb-agent.app.workbuddy.host ↗](https://geokb-agent.app.workbuddy.host/?sharecode=CPXKEW2ATY) ｜ [GitHub 网站](https://white01236.github.io/geokb/) ｜ ← [返回个人主页](https://white01236.github.io/-white01236.github.io/) ｜ 同系列项目：[CodeLoom](https://github.com/white01236/codeloom) · [GeoKB](https://github.com/white01236/geokb) · [GeoPipe](https://github.com/white01236/geotoolbox) · [DevTrack](https://github.com/white01236/devtrack)

「个人知识库智能体」的可运行骨架：把文献摘录、笔记、实验记录与遥感影像本地入库，做混合检索、带出处的问答、影像 CV 分析与综述草稿生成。默认**完全离线**，不依赖任何大模型 API，也不会编造知识库之外的结论。

## 快速启动

```bash
git clone https://github.com/white01236/geokb.git
cd geokb
pip install -r requirements.txt
python server.py
```

打开 http://127.0.0.1:8000 （可用 `PORT=8019 python server.py` 换端口）。Windows 用户也可以直接双击 `run.bat` 启动。首次启动会自动导入 `data/corpus.json` 中的 8 篇示例笔记，可随时删除或替换。运行依赖仅 `numpy`；检测到 `opencv-python` 时自动支持 JPEG/TIFF 等更多影像格式。

## 核心能力

| 模块 | 实现方式 | 输出 |
| --- | --- | --- |
| 文件导入 | Markdown / TXT / 文本型 PDF（纯标准库提取 FlateDecode 文本流与 Tj/TJ），支持 UTF-8 / GB18030、YAML front matter 的 `title` / `tags`，单文件 ≤ 5MB | 自动解析标题、标签并入库 |
| 入库与分块 | 按标题/段落切分（约 260 字，40 字重叠），保留来源、章节、段落号 | 可溯源的知识块 |
| 混合检索 | BM25 关键词 + 字符 n-gram TF-IDF 向量（512 维哈希投影）+ RRF 倒数排名融合 | 双路得分与融合排序 |
| 引用溯源问答 | 检索 top-k → 抽取最相关原句并标 `[1][2]`；无证据时明确拒答 | 答案 + 引用证据 + 工具轨迹 |
| 影像 CV 问答 | 自然语言路由到统计/直方图、NDVI、Sobel 边缘、连通域目标、两期变化检测 | 结论、指标、预览图、调用轨迹 |
| 综述草稿 | 围绕主题聚合证据，按背景/方法/数据指标/结论/待验证分组 | 带引用的 Markdown，可复制或下载 |
| 可选 LLM | 配置环境变量后改用 OpenAI 兼容接口生成带引用回答，失败自动降级 | 生成式或抽取式 |

> 说明：离线向量是确定性的词法向量，不是大模型语义向量；视觉算子为工程骨架，可用于教学与原型验证，正式业务需补充配准、辐射归一化与精度评价。

## 目录结构

```
geokb/
├── server.py              # HTTP API 与静态页面
├── app/
│   ├── store.py           # 本地 JSON 持久化、分块、示例语料导入
│   ├── importer.py        # Markdown / TXT / 文本型 PDF 文件解析与导入
│   ├── retrieval.py       # BM25 + 向量 + RRF 混合检索
│   ├── agent.py           # 意图路由、引用溯源问答、综述草稿、轨迹日志
│   ├── vision.py          # PNG/PGM/PPM 解码、PNG 编码、CV 算子
│   └── llm.py             # 可选 OpenAI 兼容生成接口
├── data/
│   ├── corpus.json        # 内置示例笔记（遥感/CV/工程）
│   ├── kb.json            # 运行时知识库（自动生成）
│   ├── images/            # 入库影像原文件
│   └── logs.json          # 智能体工具调用轨迹
├── static/                # 前端工作台（原生 HTML/CSS/JS）
├── tests/test_agent.py    # 10 项核心单元测试
├── tests/test_importer.py # 6 项文件导入单元测试
├── requirements.txt       # 依赖说明
├── run.bat                # Windows 一键启动
├── LICENSE                # MIT
└── README.md
```

## 影像使用说明

- 支持 **PNG（8-bit，灰度/RGB/RGBA）**、**PGM/PPM（P5/P6）**；安装 `opencv-python` 后支持 JPEG、TIFF 等格式。
- **NDVI**：上传两张单波段灰度图（第 1 张为 NIR，第 2 张为 Red）；若只上传 RGB 图，会用 G 通道近似 NIR 计算伪 NDVI 并明确提示。
- **变化检测**：上传两期同尺寸影像，输出平均绝对差、变化像元占比与主要变化连通域。
- 上传的影像可先「入库」保存缩略图与统计摘要，之后在影像 CV 面板直接点选复用。

## 文件导入说明

在「入库管理 → 文件导入」可直接选择本地 `.md` / `.markdown` / `.txt` / `.pdf` 文件，也可 POST `/api/import/file`：

- **Markdown**：解析 YAML front matter 中的 `title` / `tags`；否则取第一个 `#` 标题或文件名作为标题。
- **TXT**：按 UTF-8 → GB18030 → Latin-1 顺序解码，兼容中文 Windows 文本文件。
- **PDF**：纯标准库解析 `/FlateDecode` 内容流中的 `Tj` / `TJ` 文本与换行，适合文本型论文摘要与导出文本；扫描件需先 OCR，自定义字体编码的 PDF 可能乱码。
- 导入后自动分块并进入混合检索与引用溯源索引，单文件上限 5MB。

## API 一览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/health` | 文档/分块/影像数量与能力开关 |
| GET/POST | `/api/documents` | 列出或新增文本/文献/实验记录 |
| GET/DELETE | `/api/documents/<id>` | 查看原文或删除 |
| POST | `/api/import/file` | 上传 `md` / `txt` / `pdf` 文件（base64）并解析入库 `{filename, data, kind, tags}` |
| POST | `/api/images` | 上传影像（base64）并提取视觉特征 |
| GET | `/api/stats` | 文档/分块/字数、类型分布、高频标签与支持的导入格式 |
| POST | `/api/ask` | 引用溯源问答 `{query, top_k}` |
| POST | `/api/search` | 混合检索 `{query, kinds, tags, top_k}` |
| POST | `/api/vision` | 影像 CV 问答 `{query, images:[{data} 或 {image_id}]}` |
| POST | `/api/survey` | 综述草稿 `{topic}` |
| GET | `/api/logs` | 最近 100 条工具调用轨迹 |

## 接入自己的大模型（可选）

不配置时完全离线运行。需要生成式回答时设置：

```bash
# Windows PowerShell 示例
$env:GEOKB_LLM_API_KEY = "你的 key"
$env:GEOKB_LLM_BASE_URL = "https://api.openai.com/v1"   # 或任意 OpenAI 兼容服务
$env:GEOKB_LLM_MODEL = "gpt-4o-mini"
python server.py
```

系统提示词强制模型只依据检索到的证据回答并标注 `[编号]`；调用超时或失败会自动回退到离线抽取式回答。

## 测试与后续扩展

```bash
python -m unittest discover -s tests -v
```

当前 16 项单元测试覆盖分块、分词、混合检索、引用溯源与拒答、综述草稿、PNG 编解码、统计/边缘/NDVI/变化检测、意图路由以及 Markdown/TXT/PDF 文件导入。

后续可继续扩展：LaTeX 文献解析、BM25+向量之外的交叉编码器重排、KD-Tree/ORB 影像配准、C++ 计算算子绑定。

## 相关项目

个人主页：[white01236.github.io/-white01236.github.io](https://white01236.github.io/-white01236.github.io/)

同系列在研项目：

- [CodeLoom · 编程学习平台](https://github.com/white01236/codeloom)
- [GeoPipe · 小型工具箱与工具编排智能体](https://github.com/white01236/geotoolbox)

