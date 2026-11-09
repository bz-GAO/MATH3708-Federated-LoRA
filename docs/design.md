# 文件职责与维护

| 位置 | 职责 |
|---|---|
| plan_v1.pdf | 根目录下当前执行计划成品 |
| docs/plan_v1.md | PDF 的可编辑源稿与执行协议 |
| docs/SERVER_GUIDE.md / HANDOFF.md | 本机操作与当前实施状态 |
| docs/dataset_distribution.md | 公开数据分布、语言选择和来源 |
| docs/figures / data_statistics | 图表 PNG/SVG、统计快照与源表 |
| docs/archive | 旧方案与历史环境，不作为运行依据 |
| requirements.txt | 通用最低依赖 |
| requirements-server-lock.txt | 本服务器完整版本快照 |
| pyproject.toml | 包元数据与通用依赖声明 |
| configs / src / tests | 运行配置、实现与验证 |
| scripts | 训练入口、本机入口、图表与 PDF 导出 |
| data / outputs | 不入库的本机数据链接与实验材料 |

计划参数与当前实现有差异时，必须明确标注并通过实施检查后再启动正式实验。配置由 YAML 和既有命令行覆盖管理，不把未支持的新键当作功能已经生效。

机器专属路径由本地 .env 和运行清单管理，遵循工作区 AGENTS.md。目录链接不替代版本记录；Git 仓库不替代实验材料备份。
