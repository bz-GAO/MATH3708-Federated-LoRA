# 服务器操作指南

更新：2026-11-09。研究与执行协议以 [plan_v1.md](plan_v1.md) 和根目录 [plan_v1.pdf](../plan_v1.pdf) 为准；这里负责环境、入口和本地材料管理。

## 环境与依赖

本机使用项目 `.venv/bin/python`（Python 3.11.15），不继承其他环境的 site-packages。启动入口清除 PYTHONPATH/PYTHONHOME 并禁用 user site-packages，无需 activate。

依赖文件只保留两份：

| 文件 | 用途 |
|---|---|
| requirements.txt | 通用最低依赖，不是锁文件 |
| requirements-server-lock.txt | Linux/Python 3.11 实测完整版本，重建本机环境优先使用 |

锁定核心版本为 torch 2.6.0（CUDA 12.4 构建）、transformers 4.51.3、peft 0.15.2、datasets 3.6.0、numpy 2.2.6、PyYAML 6.0.3、pytest 8.4.2。没有为了排版向训练环境增加依赖。

新环境重建（已有 .venv 时不要覆盖）：

```bash
unset PYTHONPATH PYTHONHOME
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-server-lock.txt -e .
```

若系统无 python3.11，选择本机已有的 Python 3.11 解释器创建即可，不复用其他项目的包目录。旧 Windows 环境快照在 archive，仅供历史参考。

## 本地存储配置

本机 `.env` 已准备；具体模型/数据根遵循工作区 AGENTS.md，不在手册中固化绝对路径。新机器以 `.env.example` 为样板填写 HF_HOME、HF_DATASETS_CACHE，并按需设置 PYTHON、MODEL_SAVE_ROOT、PROJECT_DATA_ROOT。

已准备项目专属远程目录，并提供以下链接：

- data/raw、data/processed、data/manifests：原始、处理后数据及清单。
- outputs/checkpoints：远程适配权重及恢复状态位置。

小型日志、配置、指标留在 outputs 的独立运行目录，以 run_id/manifest 关联权重。目录和链接已就绪，但独立权重根及完整恢复尚未接入训练循环，不能据此声称已支持。

## 安全的当前检查入口

```bash
bash scripts/server.sh check
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 bash scripts/server.sh test
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 bash scripts/server.sh smoke --set output_dir=outputs/gates/offline
bash scripts/server.sh --dry-run train dolly
bash scripts/server.sh --dry-run seeds massive
```

check 仅读包元数据和 nvidia-smi，不导入模型；缺包返回非零。test/smoke 隐藏 GPU 并开启 Hub 离线模式。线程限制仅用于 CPU 检查，不改变正式训练设置。

已有验证：38 项测试通过（初次服务器复验 12.82s）、CPU 四轮冒烟完成、pip check 无依赖冲突、核心包均从本项目环境导入；真实模型/数据、CUDA 训练和新计划功能仍待验证。

## 真实运行前的条件

先完成 plan_v1 的实现清单，尤其梯度累积和模板迁移，再检查指定 GPU 空闲。Dolly 默认设备 0、MASSIVE 默认设备 1，只是预设，可在本地配置覆盖；不自动选卡或抢占。

train/seeds 子命令目前仍调用旧实现配置；生成的命令不能当作新版主表已就绪。完整实验矩阵为两任务、联邦/集中式、三种子，共 12 次训练；本地独训后置。先做短程 gate 与单种子，再锁定预算并补重复。

真实任务默认前台运行。现有输出目录非空时，训练代码会另建运行子目录；恢复与新开实验须明确区分。

## 结果和版本材料

现有输出包括 config.json、versions.json、split_manifest.json、history.json/jsonl、final_test.json 和 adapter 检查点。history 是验证成绩，final_test 才是最终测试；不能把最后一轮验证当测试主表。

后续需补运行清单、生成评分与完整轮次恢复。机器路径可进入不入库的运行记录；源码/数据版本、模型 revision 和有效配置都要能追溯。原始数据与权重不进 Git。

环境快照可这样保存：

```bash
mkdir -p outputs/environment
.venv/bin/python -m pip freeze --exclude-editable > outputs/environment/environment-freeze.txt
git rev-parse HEAD > outputs/environment/commit.txt
git diff > outputs/environment/source.patch
```

## 图表与 PDF 重绘

源材料保留在 docs/figures、docs/data_statistics；计划源稿为 docs/plan_v1.md。绘图和排版使用临时工具环境，不加入训练锁文件：

```bash
uv run --no-project --isolated --python .venv/bin/python --with matplotlib --with pyyaml python scripts/plot_dataset_distribution.py
uv run --no-project --isolated --python .venv/bin/python --with reportlab python scripts/export_plan_pdf.py
```

默认 PDF 输出到项目根目录 plan_v1.pdf。导出脚本需要系统中文字体和 DejaVu 字体；可用 --font 指定中文 TrueType 字体。PDF 渲染临时文件放忽略的 tmp/pdfs，检查后删除。

旧 PDF、数据候选与实现说明集中在 docs/archive，保留来源而不作为当前执行指令。
