# 数据量与客户端分布核对

核对日期：2026-11-09。这里是发布方/托管平台的公开统计，不是本地下载、长度过滤或 LLM 筛选后的实测结果。

## MASSIVE：语言数量是否对称

数据卡的 train/dev/test 表中，52 个 locale 均列为 11,514 / 2,033 / 2,974 条，即每语言三份划分合计 16,521 条。每语言在全 52 locale 的对应划分中占 1/52，约 1.9231%。

主线已确定只选以下四种语言，一个语言对应一个客户端：

| 语言 | 官方 locale | train | dev | test | 所选四语言内占比 |
|---|---|---:|---:|---:|---:|
| 英语 | en-US | 11,514 | 2,033 | 2,974 | 25% |
| 中文 | zh-CN | 11,514 | 2,033 | 2,974 | 25% |
| 法语 | fr-FR | 11,514 | 2,033 | 2,974 | 25% |
| 日语 | ja-JP | 11,514 | 2,033 | 2,974 | 25% |

旧十语言候选中的德语、西班牙语、韩语、阿拉伯语、印地语和葡萄牙语不纳入本轮主线。缩小范围是为了控制实验规模，不是因为这些语言在发布统计中样本不足。MASSIVE 配置已同步为四语言、四客户端。

旧 YAML 的 pt-BR 与发布表提供的 pt-PT 不一致；当前已移除葡萄牙语，故本轮不会请求该无效 locale。以后若重新引入，必须使用实际发布的 locale。

官方说明这是对应内容的平行数据。因此数量设计是对称的，但各语言的 token 数、表达长度、标注质量、筛选保留率和模型熟悉程度仍可能不同；当前尚未逐条核对原始 ID、意图频数和有效样本。

各语言使用相同训练样本上限；当前配置仍为每语言 4,000 条，四端最多共 16,000 条，具体训练预算留待后续确定。筛选后的实际保留比例另行报告，不能将本表的 25% 直接作为最终实测比例。

[所选四语言 CSV](data_statistics/massive_selected_language_counts.csv) · [完整 52 locale CSV](data_statistics/massive_published_language_counts.csv)。

## Dolly：任务样本量

Dolly 为英语数据集，公开聚合统计给出总计 15,011 条。八类原始样本分布如下；正式划分和筛选后需重新统计。

| 任务类别 | 数量 | 占比 |
|---|---:|---:|
| open_qa | 3,742 | 24.93% |
| general_qa | 2,191 | 14.60% |
| classification | 2,136 | 14.23% |
| closed_qa | 1,773 | 11.81% |
| brainstorming | 1,766 | 11.76% |
| information_extraction | 1,506 | 10.03% |
| summarization | 1,188 | 7.91% |
| creative_writing | 709 | 4.72% |

最大类别与最小类别数量约相差 5.28 倍。保留自然分布会同时引入任务与数据量差异；不能将其声称为严格控制样本量后的任务异质性结论。

八客户端按任务划分同一训练池，不意味着八次训练全量数据。当前实现复用一个底座，依次加载各客户端适配状态；相同全参与轮数、本地 epoch 和总训练样本下，主要训练量取决于总 token，额外开销来自独立优化器调用、batch 尾部、适配状态处理和聚合等。通信载荷随参与客户端数增加。具体耗时仍须 GPU 首跑确认。

当前保留八任务客户端，不合并。以后如确需减少为四个客户端，可保持全部样本与八种任务标签，仅合并客户端：开放问答与一般问答；材料问答与抽取及摘要；分类；头脑风暴与创意写作。合并后的数据量约为 5,933 / 4,467 / 2,136 / 2,475，属于混合任务客户端，会改变异质性定义，尚未决定采用。

## 分布图

根据公开统计重绘，未复制原始数据或借用不可对应到当前子集的宣传图。下图展示已确定的四语言子集，四语言各占 25%。

![公开数据量分布](figures/dataset_client_distribution.png)

[矢量 SVG](figures/dataset_client_distribution.svg) · [Dolly 任务 CSV](data_statistics/dolly_published_task_counts.csv) · [来源与统计快照](data_statistics/published_counts.json)

图表保留 PNG（预览）与 SVG（矢量排版），绘图输入 CSV/JSON 与脚本一并保存。不再保留重复的十语言候选中间图；详见 [图表说明](figures/README.md)。

## 来源

- [MASSIVE 数据卡及分语言划分表](https://huggingface.co/datasets/AmazonScience/massive#data-splits)
- [Amazon 官方对平行数据的说明](https://www.amazon.science/blog/amazon-releases-51-language-dataset-for-language-understanding)
- [MASSIVE 官方仓库与版本说明](https://github.com/alexa/massive)
- [Dolly 官方数据卡](https://huggingface.co/datasets/databricks/databricks-dolly-15k)
- [Hugging Face Dolly 完整聚合统计](https://datasets-server.huggingface.co/statistics?dataset=databricks%2Fdatabricks-dolly-15k&config=default&split=train)
