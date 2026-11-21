# 当前交接

当前执行依据：根目录 `plan_v1.pdf` 和 `docs/plan_v1.md`。历史方案在 `docs/archive/`，不替代新版计划。

## 已完成

- 项目独立 Python 3.11.15 环境；完整版本在 `requirements-server-lock.txt`，通用最低依赖在 `requirements.txt`。
- 53 项离线测试通过（13.61s），包含不等长监督 token 累积、尾组、大 batch 数值对照，及带 dropout/服务器动量/压缩残差的完整轮次恢复；检查结果不是 CUDA 训练验证。
- MASSIVE 四语言 en-US/zh-CN/fr-FR/ja-JP、四客户端配置已同步。
- 项目独立远程模型/数据目录和四个本地数据/检查点链接已准备，真实路径在忽略的 .env。
- 新版执行计划、数据统计、当前图表 PNG/SVG 与重绘脚本已保留。
- 2026-11-16：Qwen2-0.5B-Instruct、Dolly 和 MASSIVE 官方 1.1 已下载到约定的远程目录。模型 revision 为 `c540970f9e29518b1d8f06ab8b24cba66ad77b6d`，Dolly revision 为 `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a`；文件哈希及来源见 `data/manifests/download_manifest.json`。
- 下载验证见 `data/manifests/download_validation.json`：模型与 tokenizer 已离线 CPU 加载，权重哈希与官方一致；Dolly 15,011 条、八类；MASSIVE 52 个语言文件均可解析，所选四语言各 train/dev/test 为 11,514/2,033/2,974，60 类意图及对应 ID/划分一致。尚未筛选、训练或评价，也未验证 GPU 前向。

## 本轮实现对齐（2026-11-16）

- 两个真实配置已统一为固定 revision 的本地 Qwen2-0.5B-Instruct，FP32 参数、BF16 autocast；LoRA 与优化参数按 plan_v1。
- Dolly 官方模板、回答监督边界、先固定划分后长度筛选；MASSIVE 官方文件及固定 60 类编号；处理结果带来源哈希、校验与配置签名。
- 数据准备已实跑：Dolly train/val/test = 12,127/1,343/1,491（去重 15、过长 35）；MASSIVE = 16,000/8,132/11,896（训练池去重 1,281，再按每语言 4,000 封顶）。报告在 data/processed/*.report.json，未调用 LLM。
- 梯度累积、有效 token/样本归一化、尾组裁剪与更新、单样本异常计数；模型/OOM/程序错误不吞掉。
- 独立远程权重根、初始化/逐轮/final 原子检查点，完整随机状态、训练/通信预算及策略/压缩状态恢复；小型中断与连续运行的参数逐位一致。
- 未微调与检查点评价、完整四语言测试和宏平均、冻结测试样本生成、匿名 0–6 评分材料及评分导入、通信/训练量曲线和源表入口。
- 真实模型各做一次隔离 CPU FP32 更新：Dolly LoRA 2,162,688 个可训练参数；MASSIVE 加分类头共 2,216,448。有限 loss、LoRA/分类头更新通过，CUDA 未初始化；记录在 outputs/gates/plan_v1_alignment/real_cpu_gate.json。

## GPU 可用性检查（2026-11-16）

- 仅使用空闲 GPU 0，前台顺序执行，全部进程已退出；最终核对显存 1 MiB、利用率 0%。未启动正式训练。
- Dolly 与 MASSIVE 各完成一轮 BF16 联邦和集中式 gate，每端最多训练 4 条、验证/测试各 2 条。所有 loss 有限，LoRA/分类头更新通过；Dolly 集中式也覆盖完整四步梯度累积。
- Dolly 生成 8 条，每类 1 条、最多 32 个新 token，输出与截断标记可读取；这不是正式 240 条质量评分。
- MASSIVE 额外做真实 CUDA 两轮连续训练与中断恢复对照（每端 1 条），最终参数逐位一致。集中式小样本 gate 峰值 allocated 显存约 3.40 GiB，不代表正式 batch/最长序列显存。
- 报告：outputs/gates/gpu_usability/usability_report.json；原始运行、检查脚本与日志/指标均在同目录。语义审核和正式实验收益尚未验证。
- gaozhiqiao 与本项目 VS Code 工作区已关闭 Python 终端自动激活；本项目默认解释器设为自己的 .venv。设置影响新终端，已激活终端需重开。

## 下一个动作

代码、真实数据与小预算 GPU 路径已跑通。后续先确认是否需要训练池语义审核，再校准正式单种子预算、较大 batch/长序列资源和生成评价；空闲卡仍需运行前重新核对。正式训练结果与 gate 分开，预算锁定后再补种子。

## 执行约定

保留已有用户改动，运行默认前台；未明确要求时不启动后台监督。实际显存、吞吐、准确率与通信优势尚无结果，不能预写结论。记录实际配置、数据版本、有效样本及失败原因。

提交与推送状态以 Git 历史为准；机器配置、数据与权重不随源码提交。
