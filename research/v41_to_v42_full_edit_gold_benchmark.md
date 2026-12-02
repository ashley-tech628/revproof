# V41 审查、V42 融合架构与官方 gold 评测

## V41 的实际信号

审查 `v41_review.tgz` 的完整逐例输出。训练文章留出 100 篇：原稿 37 篇银标全文精确匹配，修复后 36 篇；新增 0，损失 1。冻结困难 30 篇：3→3，新增与损失均为 0。V41 的 90/100 和 26/30 条输出只是 KEEP。少量 REPLACE 中，蜘蛛科别和手球队名出现证据回退；Dillon Powers 一例删除了过期的 MLS 关系，但没补上苏格兰联赛。这些结果不支持让 V41 修复器接管基线。

V27 的合成负例比较器 9→4，V29b T5Gemma 在首 30 篇没有扩展 Qwen 候选上限，V35 零样本 30B 在困难 30 篇的预测位置 3→2，V40 自由关系计划在 30 篇训练样本没有增量精确候选。V31 的多位置候选增加了事后上限，但 V39 的谨慎换选 16→16。不要把这些候选上限写成系统成绩。

## 结构变化

现有 V21 Qwen3-14B 主模型只写一个短片段；这不覆盖 FRUIT gold 中的多句替换、插入与删除。因此 V42 新增 **完整编辑脚本专家**：输入官方旧文章和全部证据，输出 `[n]` 复制原句、`(m)` 引用证据及必要的新句。程序展开编辑脚本，保留未改原句。它用官方 train 分片 0–7 最多 60,000 个合格样本训练 Qwen3-14B QLoRA，默认 12,000 步、有效 batch 4，每 100 步保存检查点。train 8–9 保留给真实候选比较与开发检查；gold_test 不用于训练、调阈值或选检查点。

第二个专家是已有 V21 局部 Qwen14，负责短事实替换；它使用训练好的句子证据选择器和 span 定位器。表格值复制专家只在行、列和主体可靠对齐时产生候选。三个分支生成完整文章，晚期融合默认保留有效的完整编辑脚本，仅在其结构无效时使用表格或局部候选。这是防止 V41/V27 式退步的**初始保守策略**，并不保证提高分数。若要训练较激进的比较器，先在 gold 之外收集三分支真实候选，以文章分组训练并用人工证据支持审查；不得根据 gold 分数调融合阈值。

## 官方 gold 对比

官方仓库提供 `gold_test/article_pairs.update.diff.all.text.reference.tfrecords`，914 篇人工核验证据样本。V42 的 `prepare_gold_v42` 导出 inputonly 与 inputlabels。推理程序只接受三个白名单字段的 inputonly，全部 914 篇推理完成后才运行 `score_gold_v42`。主对比指标为官方定义的 UpdateROUGE-1/2/Lsum：逐篇抽取原文没有的新增句，再使用 `rouge_score` 的 RougeScorer 与 BootstrapAggregator。另报全文精确匹配、改动数和回退复制数，但不把这些说成论文官方指标。官方仓库尚未发布 NER/unsupported-token 评测脚本，因此不在比较表里伪造相同口径的实体或无支持 token 分数。

论文在同一 gold 集上报告 EdiT5-3B 的 UpdateROUGE-1/2/L 为 **47.4 / 34.0 / 41.1**；2026 年后续研究所报 QLoRA Llama-3-8B 为 **44.8 / 32.9 / 39.5**。必须先获得 V42 的 914 篇结果，才可计算差距。以前 300 篇银标短片段 exact 或编辑 F1 与上述数值没有可比性。

## 运行步骤

1. 上传 `revproof_v42_full_edit_gold_datahub.zip` 到 DataHub 的 home，解压到 `~/revproof`。
2. 运行 `bash tools/run_v42_official_gold_datahub.sh check`、`download`、`prepare`、`train`、`infer`、`score`。`train` 和 `infer` 逐条/逐步打印并在 `runs/` 下保存可续跑状态；数据文件存 `/tmp` 以避开 home 配额，重启后重新执行 `download`。第 1500 步检查点在官方开发分片的固定 50 篇上，1536-token 推理比 1024-token 推理的 UpdateROUGE-1/2/Lsum 从 29.21/23.67/27.58 升到 37.87/29.56/35.04，11 篇超长输入全部恢复，精确匹配仍为 2/50。因此正式 gold 推理预先固定为 1536 token；这不是 gold 调参。
3. 先看 `runs/v42_gold_full_edit14_ctx1536/official_gold_metrics.json`。如需探索融合，再运行 `local`、`fuse`，比较两份 gold 指标；**这些 gold 分数只能用于最终报告，不能用于调策略**。本次代码的融合策略已固定为 `invalid_only`。

## 来源

- [FRUIT 论文](https://aclanthology.org/2022.naacl-main.269/)
- [官方数据与评测说明](https://github.com/google-research/language/tree/master/language/fruit)
- [官方 UpdateROUGE 实现](https://github.com/google-research/language/blob/master/language/fruit/metrics.py)
- [2026 年 FRUIT 实证对比](https://aclanthology.org/2026.gem-main.28.pdf)
