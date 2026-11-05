# MBL_CKG

**基于代码知识图谱的方法级软件缺陷定位**

MBL_CKG 将 Java 源码的结构信息与缺陷报告的文本信息进行跨模态对齐，为缺陷报告生成方法级候选排序。本仓库提供从知识图谱构建、表示学习到定位评估的完整实验流程，以及组件消融与结果汇总工具。

[快速开始](#快速开始) · [实验复现](#实验复现) · [消融实验](#消融实验) · [项目结构](#项目结构) · [测试](#测试)

## 方法概述

- **代码知识图谱**：解析 Java 源码，提取代码实体、关系及方法位置。
- **查询重构**：结合规则识别与 CodeBERT 候选评分，从缺陷报告中提取并加权查询词。
- **表示与对齐**：使用 TransH 学习图谱嵌入，以 Word2Vec 表示查询，并学习跨模态投影矩阵 W。
- **方法级定位**：计算对齐后的相似度，聚合为方法得分，使用 Top-1/5/10、MAP 和 MRR 评估。

```mermaid
flowchart LR
    A[Java 源码快照] --> B[代码知识图谱]
    B --> C[TransH 嵌入]
    D[缺陷报告] --> E[规则识别与 CodeBERT 评分]
    E --> F[Word2Vec 查询表示]
    C --> G[跨模态对齐 W]
    F --> G
    G --> H[方法级聚合与排序]
    H --> I[Top-K / MAP / MRR]
```

## 数据集

仓库包含以下三个项目的缺陷报告 XML 及补充描述 JSON。运行时自动克隆对应源码仓库，并使用固定提交构建源码快照。

| 数据集 | XML 报告数 | 源码仓库 |
| --- | ---: | --- |
| AspectJ | 593 | `eclipse/org.aspectj` |
| SWT | 4,151 | `eclipse-platform/eclipse.platform.swt` |
| Eclipse_Platform_UI | 6,495 | `eclipse-platform/eclipse.platform.ui` |

固定快照提交定义在 [config.py](config.py) 的 `SNAPSHOT_COMMITS` 中。表中数量为原始报告总数；实际评估数量取决于能否解析出方法级真值，以指标文件中的 `n` 为准。

## 快速开始

### 1. 安装环境

已记录的实验环境为 **Windows、CPython 3.13.5**，依赖版本固定在 [requirements.txt](requirements.txt)。请先安装 Git，并在克隆本仓库后进入项目根目录。

Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Linux / macOS 的虚拟环境创建与激活方式如下；本仓库未提供这两个平台的实验一致性验证：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

后续命令均在已激活的虚拟环境和项目根目录中执行。

### 2. 运行完整流程

```bash
python run.py --stage all --dataset AspectJ
```

首次运行会克隆源码、加载 CodeBERT 并生成模型与中间产物，需要能够访问 GitHub 和 Hugging Face，或提前准备相应的本地缓存。

运行另外两个数据集：

```bash
python run.py --stage all --dataset SWT
python run.py --stage all --dataset Eclipse_Platform_UI
```

### 3. 查看结果

评估结果会打印到终端，并写入 `cache/metrics_<dataset>.json`，其中 `<dataset>` 为数据集名称的小写形式，例如 `cache/metrics_aspectj.json`。

指标文件包含 Top-1/5/10、MAP、MRR、评估报告数及相关运行信息。已有消融结果表见 [全量训练协议结果](docs/ablation-tables.md) 和 [70% 训练协议结果](docs/ablation-tables-h0.7.md)。

## 实验复现

### 分阶段运行

完整流程按以下顺序执行，也可以单独运行某个阶段。后续阶段依赖此前生成的产物。

| 阶段 | 功能 | 主要产物（以 AspectJ 为例） |
| --- | --- | --- |
| `kg` | 解析源码，构建代码知识图谱 | `cache/kg_aspectj.json` |
| `transh` | 训练图谱嵌入 | `cache/transh_aspectj.npz` |
| `query` | 重构缺陷报告查询 | `cache/queries_aspectj.json` |
| `align` | 训练跨模态投影矩阵 | `cache/alignment_aspectj.npz` |
| `eval` | 方法排序与指标计算 | `cache/metrics_aspectj.json` |

```bash
python run.py --stage kg --dataset AspectJ
python run.py --stage transh --dataset AspectJ
python run.py --stage query --dataset AspectJ
python run.py --stage align --dataset AspectJ
python run.py --stage eval --dataset AspectJ
```

### 训练与评估协议

| 协议 | 参数 | W 的训练与评估范围 | 投影与指标目录 |
| --- | --- | --- | --- |
| 全量训练（默认） | `--w-train-frac 1.0` | 使用全部报告训练 W，并在同一报告集上评估 | `cache/` |
| 时间顺序划分 | `--w-train-frac 0.7` | 按报告时间排序，前 70% 训练 W，其余报告评估 | `cache/h0.7/` |

执行时间顺序划分协议：

```bash
python run.py --stage all --dataset AspectJ --w-train-frac 0.7
```

该划分针对投影矩阵 W；知识图谱和查询表示沿用共享产物。默认全量训练协议的指标不代表独立测试集上的泛化性能。

### 默认配置

| 配置项 | 默认值 |
| --- | --- |
| 随机种子 | `42` |
| 嵌入维度 | `300` |
| TransH 训练轮数 | `50` |
| 对齐训练轮数 | `100` |
| 查询表示 | Word2Vec |
| 聚合方式 | 方法自身三元组得分的算术均值 |
| 候选方法范围 | 缺陷报告 `files` 字段指定文件中的方法 |

如需在全部方法中检索，可在命令中加入 `--all-candidates`。这会改变评估候选范围，应与默认设置分别比较。完整参数定义见 [config.py](config.py)，命令行选项可通过 `python run.py --help` 查看。

复现时请保持依赖版本、数据、源码快照和模型修订一致。CodeBERT 使用 `microsoft/codebert-base`，修订固定在 `Config.codebert_revision`；加载失败时，默认查询候选评分会降级。NLTK 语料是否可用也会影响停用词和词形处理，比较实验时应保持一致。

## 消融实验

消融实验与主流程共用实现，通过配置开关切换组件。运行前，应先完成对应数据集及训练协议的主流程，准备基准指标和共享产物。

| 实验轴 | 比较内容 | 变体标签 |
| --- | --- | --- |
| A | 规则识别、CodeBERT 评分及类/包衰减项 | `a_rule_only`、`a_cb_only`、`a_decay` |
| B | Word2Vec 与 CodeBERT 查询向量 | `b_cb_vec` |
| C | 去除跨模态投影 W | `c_no_W` |
| D | 最大值与注意力聚合 | `d_max`、`d_attn<tau>` |
| E | 去除查询重构 | `e_nqr` |
| F | 去除关系项、仅使用实体 | `f_nri`、`f_nri_entities` |
| G | 按时间顺序划分 W 的训练集 | `g_heldout` |
| H | 方法实体项及其权重 | `h_entity`、`h_entity_x2`、`h_entity_x0.5`、`h_entity_only` |

运行单个实验轴或指定变体：

```bash
python run.py --ablate --axis A --dataset AspectJ
python run.py --ablate --tag d_attn0.3 --dataset AspectJ
```

在 70% 训练协议下运行全部实验轴：

```bash
python run.py --stage all --dataset AspectJ --w-train-frac 0.7
python run.py --ablate --axis all --dataset AspectJ --w-train-frac 0.7
```

G 轴固定使用 `0.7` 的训练比例。因此，默认全量训练协议下请分别运行 A、B、C、D、E、F、H 轴；直接使用默认比例运行 `--axis all` 会在 G 轴因协议不一致而停止。

变体产物使用标签区分，例如 `metrics_aspectj.a_rule_only.json`。重新执行查询、对齐和评估阶段会重新计算，当前驱动不提供这些阶段的断点续跑。

### 汇总结果

```bash
python render_ablation.py
```

脚本读取 `cache/ablation_<dataset>.json` 及协议子目录中的汇总文件，生成 `docs/ablation-tables.md`、`docs/ablation-tables-h0.7.md` 等 Markdown 表。注意力温度曲线表仅包含已运行的温度点。

## 项目结构

```text
.
├── dataset/                 # 三个项目的报告 XML 与补充描述
├── docs/                    # 消融实验结果表
├── tests/                   # 流程、组件与回归测试
├── alignment.py             # 跨模态对齐
├── config.py                # 实验配置、快照和变体定义
├── evaluate.py              # 真值解析与指标计算
├── java_parse.py            # Java 源码解析
├── kg_builder.py            # 代码知识图谱构建
├── localizer.py             # 方法级评分与排序
├── query_reformulator.py    # 查询重构与 CodeBERT 评分
├── render_ablation.py       # 消融结果汇总与表格渲染
├── repo_manager.py          # 源码克隆与 Git 历史读取
├── run.py                   # 主流程与消融实验入口
├── transh.py                # TransH 嵌入训练
└── requirements.txt         # 固定依赖版本
```

`repos/` 和 `cache/` 在运行时生成，分别保存源码仓库和实验产物。它们与 `.venv/`、模型文件一起由 `.gitignore` 排除，首次从 GitHub 获取项目后需要运行流程生成。Word2Vec 使用 `cache/w2v_<dataset>.model`，无需额外准备根目录模型。

## 测试

快速检查数据加载和流程入口：

```bash
python -m pytest tests/test_run_smoke.py -q
```

运行非慢速测试，排除依赖完整本地实验产物的指标回归测试：

```bash
python -m pytest tests -m "not slow" --ignore=tests/test_ablation_regression.py
```

准备好三个数据集的默认图谱、嵌入、查询、投影和基准指标后，可单独运行指标回归测试。该测试会执行实际评估并重写指标文件，优先使用相邻的 `.bak` 文件作为参考值：

```bash
python -m pytest tests/test_ablation_regression.py -v
```
