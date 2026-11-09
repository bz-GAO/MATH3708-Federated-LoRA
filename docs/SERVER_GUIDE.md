# 服务器交接指南

更新：2026-11-09。以本文件和 pipeline_v0_notes.md 为当前操作依据，PDF 为阶段方案。

## 1. 获取私有仓库

仓库：`bz-GAO/MATH3708-Federated-LoRA`。服务器需要具备该私有仓库的读取权限。
配置有权限的 SSH key 后：

```bash
git clone git@github.com:bz-GAO/MATH3708-Federated-LoRA.git
cd MATH3708-Federated-LoRA
git rev-parse HEAD
```

也可用 HTTPS 克隆，通过凭据管理器或交互认证登录，不把 token 写进 URL、脚本或仓库。

```bash
git clone https://github.com/bz-GAO/MATH3708-Federated-LoRA.git
```

## 2. 建立服务器环境

先确认 GPU/驱动、可用磁盘和 Python。可从 Python 3.11/3.12 环境开始，但不是已验证的 Linux 配置。
`docs/local_cpu_versions.json` 仅记录本地通过测试的版本，不是 CUDA 锁文件；不要照搬 Windows 虚拟环境。

```bash
nvidia-smi
python --version
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

先按服务器驱动与 [PyTorch 官方安装选择器](https://pytorch.org/get-started/locally/) 安装相容的 GPU 版 PyTorch，再执行：

```bash
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
python -m pytest -q
python scripts/train.py --config configs/smoke.yaml --set output_dir=outputs/gates/offline
```

当前应有 38 项测试通过。若失败先判断环境或实现问题，不以继续完整训练替代排错。
首轮验证成功后保存环境快照：

```bash
mkdir -p outputs/environment
python -m pip freeze > outputs/environment/requirements-server.txt
nvidia-smi > outputs/environment/nvidia-smi.txt
git rev-parse HEAD > outputs/environment/commit.txt
export HF_HOME="$PWD/hf_cache"
```

默认使用官方 Hugging Face；网络需要时再配置可信镜像。依赖目前是最低版本约束，首次成功后应保存服务器实际版本和模型/数据 revision。

## 3. 真实数据与 GPU 首跑

以下会下载真实模型/数据并训练一轮；先跑一个任务，检查成功后再跑另一个。

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train.py --config configs/a100.yaml --set fed.rounds=1 output_dir=outputs/gates/dolly
CUDA_VISIBLE_DEVICES=0 python scripts/train.py --config configs/a100_massive.yaml --set fed.rounds=1 output_dir=outputs/gates/massive
```

检查模型确实在 GPU；loss 有限；参数发生变化；训练、验证、测试边界没有混用；各客户端样本数正常；Dolly 过滤/截断统计合理；MASSIVE 语言/意图映射正常。记录显存峰值、耗时和吞吐，不要求一轮验证成绩必然提高。

重点风险：MASSIVE 加载与 parquet 回退尚未验证。若失败，应先检查源数据配置和字段，不盲目切换库版本或伪造回退数据。保留官方 train/validation/test 边界；当前官方验证路由只支持 domain 客户端。

## 4. 固定协议后运行主表

用验证集校准少量参数和总预算，然后锁定配置。每任务、每模式都从共同预训练模型重新开始。Dolly 和 MASSIVE 不串行接续。

```bash
mkdir -p outputs/logs
for task in dolly massive; do
  cfg=configs/a100.yaml
  if [ "$task" = massive ]; then cfg=configs/a100_massive.yaml; fi
  for mode in local_only federated centralized; do
    CUDA_VISIBLE_DEVICES=0 python -u scripts/run_seeds.py --config "$cfg" \
      --set fed.mode="$mode" output_dir="outputs/main/${task}/${mode}" \
      > "outputs/logs/${task}_${mode}_$(date +%Y%m%d_%H%M%S).log" 2>&1 || exit 1
  done
done
```

建议在 tmux 会话中运行。默认 42/43/44 三个训练种子，数据种子固定；共 18 次完整训练。先根据 gate 耗时估算预算。两张卡可分配两个独立进程并使用不同目录，不启用当前代码未实现的多卡训练。

## 5. 结果在哪里、怎样读

每个实际运行目录包含：

- config.json / versions.json：有效配置与软件版本。
- split_manifest.json：客户端划分、数据哈希与基础过滤统计。
- history.json/jsonl：每轮验证成绩、训练预算、通信载荷估算。
- final_test.json：固定训练预算结束后的测试成绩。
- adapter_final.pt：联邦/集中式 adapter，或 local_only 全部客户端 adapter。
- 多种子批次目录 summary.json：各次最终分数及均值、样本标准差。

脚本会打印实际输出路径；已有目录非空时自动创建新的运行子目录，禁止凭默认路径猜测覆盖结果。
历史 mean_local_eval_* / global_eval_* 字段属于验证集。不要用最后一轮验证成绩替代最终测试主表。每次先算客户端平均成绩，再对多次独立运行求均值；不平均权重，不只选最佳种子。
默认 domain 客户端适合逐任务/语言分析；混合领域的客户端测试集合可能重叠，不能当作互斥样本统计。

## 6. 检查点、恢复与结果备份

检查点用于重建模型评价，不支持精确中断续训。重建相同底座/LoRA结构，先加载 adaptation_state（包含冻结 FFA A 等），再加载 adapter 或选定 client_adapters。不要忽略底座 revision、tokenizer 与分类头。
服务器动量、量化残差、所有随机数状态未完整保存；中断实验应独立重跑并保留失败记录。

outputs 不进入 Git。将日志、环境快照、配置、清单、最终成绩和必要检查点复制到独立持久存储；不要只留在临时计算节点。筛选出的报告结果可放入 docs/results/，注明 commit、配置和种子，避免提交原始数据或大型权重。

## 7. 后续协作与研究边界

修改前记录 git status 和 commit；使用独立分支，先测试再提交。拉取前确认本地改动已保存，使用 git pull --ff-only，避免覆盖工作。
算法扩展先完成主表，再选 FedProx 或 FFA-LoRA 等一个方法。数据过滤对照保持共同测试集，加入等量随机子集。AI 筛选、生成质量人工审核、严格续训均未实现；收益、耗时、真实网络效率不能预写成结论。
