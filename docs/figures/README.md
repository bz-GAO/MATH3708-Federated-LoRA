# 数据分布图材料

- `dataset_client_distribution.png`：当前主图，Dolly 八任务与 MASSIVE 已选四语言；用于预览。
- `dataset_client_distribution.svg`：相同内容的矢量版，用于最终 PDF 排版。
- 数据及来源快照在 `../data_statistics/`，统计口径与限制见 `../dataset_distribution.md`。
- 绘图源代码：`../../scripts/plot_dataset_distribution.py`。只读取已保存的公开统计；语言名单读取 MASSIVE YAML，不联网、不调用模型。

在项目根目录重绘（绘图库使用临时环境，不加入训练依赖）：

```bash
uv run --no-project --isolated --python .venv/bin/python --with matplotlib --with pyyaml python scripts/plot_dataset_distribution.py
```

这些文件作为手册和最终 PDF 的来源材料留在项目中，未放入会被忽略的 outputs 或临时目录。公开数量不是本地清洗后的实测结果，后续实际保留率应另行报告。

PDF 直接引用当前 PNG；SVG 与绘图输入保留用于后续改版。十语言候选中间图已清理。
