# 项目目录规范

每个地方放什么、为什么，新成员看完这页就够了。

```
course project/
├── README.md                # 项目门面：是什么、怎么跑、实验设计
├── pyproject.toml           # 包定义与依赖（pip install -e . 可编辑安装）
├── requirements.txt         # pip 依赖清单（含服务器安装说明）
├── .gitignore
├── conftest.py              # pytest 的 import 路径引导
│
├── configs/                 # 【配置】一切可调参数只住在这里，代码不硬编码
│   ├── smoke.yaml           #   本地 CPU 冒烟：微型模型 + 合成数据，零下载
│   ├── a100.yaml            #   服务器 A：Dolly-15k 生成式主线（Qwen2.5-0.5B）
│   └── a100_massive.yaml    #   服务器 B：MASSIVE 判别式第二数据集
│
├── src/fedlora/             # 【源码】唯一的实现代码，按职责分子包
│   ├── config.py            #   YAML 加载 + 命令行点号覆盖
│   ├── data/
│   │   ├── tasks.py         #   数据集注册表：mock/mock_cls/dolly/massive，新数据集加 _xxx()
│   │   └── splits.py        #   三种非 IID 划分：iid / dirichlet / domain
│   ├── models/
│   │   ├── loader.py        #   模型构建（离线微型/HF 预训练）+ LoRA 挂载
│   │   └── cls.py           #   判别式封装：底座 + 分类头（头随 LoRA 一起联邦）
│   ├── fed/
│   │   ├── client.py        #   客户端本地训练、批处理（lm / cls 两种任务、prompt mask）
│   │   ├── agg.py           #   联邦聚合：所有可训练参数（LoRA+头）的加权平均
│   │   ├── strategies.py    #   联邦策略：FedAvg / FedAvgM / FedProx（复现论文加类即可）
│   │   ├── compress.py      #   通信层：上传 delta 量化（int8/int4）+ 误差反馈
│   │   └── loop.py          #   主循环：federated / local_only / centralized、通信量统计
│   └── eval/
│       └── metrics.py       #   loss / ppl（生成式）与 loss / accuracy（判别式）
│
├── scripts/                 # 【入口】薄封装，只做参数解析后调 src
│   └── train.py             #   训练入口（唯一常用命令）
│
├── tests/                   # 【测试】划分/聚合的正确性单测 + 端到端冒烟
│   ├── test_splits.py
│   ├── test_agg.py
│   └── test_smoke_e2e.py
│
├── docs/                    # 【文档】设计、进展、讨论，全在 git 里
│   ├── SERVER_GUIDE.md      #   ⭐ 服务器接手指南：自包含，LLM 助手/新同学从这里开始
│   ├── design.md            #   本文件：目录规范
│   ├── introduction.md      #   动机与背景（报告 introduction 素材）
│   ├── dataset-candidates.md#   数据集候选与取舍（组内讨论用）
│   └── progress.md          #   进展流水账：每次阶段产出记一笔
│
├── outputs/                 # 【输出】实验产物，git 忽略
│   └── <config名>/          #   history.jsonl（逐轮指标）、adapter_*.pt（检查点）
│
├── data/                    # 【数据】本地保留的原始/中间数据文件，git 忽略
│
└── hf_cache/                # 【缓存】模型与数据集下载缓存（HF_HOME 指到这里），git 忽略
```

## 几条约定

1. **配置与代码分离**：改实验 = 改 YAML（或命令行 `--set a.b=v`），不改代码。
2. **输出不入库**：`outputs/`、`data/`、`hf_cache/` 都被 git 忽略；要留档的指标
   （`history.jsonl`）拷到 `docs/` 下或贴进 progress.md，再提交。
3. **本地零下载**：冒烟路径只用代码内构造的微型模型 + 合成数据，不联网、
   不下载任何模型/数据集文件；真实模型与数据的下载只发生在服务器。
4. **提交前跑 `pytest -q`**，冒烟不过不合入。
