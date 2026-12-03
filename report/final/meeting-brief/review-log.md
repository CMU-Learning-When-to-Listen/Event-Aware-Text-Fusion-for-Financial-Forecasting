# Review and revision record
第一轮，研究历史与学术主张：从2026年10月21日初始提交至PR139的提交和全部状态PR复核，并读已提交中期报告开场及GS-Fuse原论文。修正成员工作归属；明确90.7%属于我们旧划分；区分合并、关闭、提案、smoke与完整结果。此后新增的八日结果由另一分析独立重算并核对来源与冻结顺序。
第二轮，课程评审与新同学视角：两个AI辅助复核分别检查课程评分项／证据边界，以及新听众是否理解任务。实际修改包括MAE与基点定义、旧新预测期分离、14:00发布和14:05决策例子、171篇候选与170篇段落可用文本、重叠价格窗口不等于独立公告、一个未来token复制六次及无价格次要参考的准确命名。
再次复核：上述关键歧义已解决。所有区间与样本范围保留；未把区间跨零说成等价，未把训练能拟合说成未来能预测，未把八日检查说成严格确认或将30项验收说成33/33。英语稿约530词，4:45为目标，仍须真人计时排练。
第三轮，实际交付与可读性：检查中文显示、图文分页、单位、脚注与链接，并为最终展示图提供PNG、SVG和PDF。Word是组会讨论稿；正式8–10页报告、PPT与视频录制／提交仍需对应制作和检查。审阅视角是AI辅助模拟，不是实际教授审阅，也不保证成绩。

二次学术复核还补充了R3分数覆盖四个OHLC通道与140步路径，并在口述中明确“完成bar在收盘时可得”是条件假设；两种预测任务不能混成同一指标。

## English revision and contribution case — December 2

The revised Chinese and new English guides place Nicole first at her request. An attribution review grounded the proposed first-author case in scientific formulation, methodology, validation, analysis and synthesis; it retained Adaeze's R0–R3 design, Joye/Zhaohan's fusion/cache/tracking work, and Jessica/Ziyun's Q-Former and Fed-source contributions. The proposal is not represented as a team agreement. AI assistance remains disclosed, and the historical submitted report is unchanged.

An additional read-only research/novice review checked the English sources and contribution table. Three corrections were accepted: the 35 trading bars can span market-closure gaps; text controls test incremental predictive information rather than establishing causal isolation; previous-announcement inputs are conditional on eligibility and explicitly masked availability. Interval interpretation was also qualified as exploratory and method-dependent.

The English guide adds a concrete forecast clock and definitions of OHLC, return, basis points, MAE, persistence, representations, attention, prediction tokens, residuals, checkpoints, selection and frozen evaluation. A four-part reading map, heading colors and native table structure distinguish the narrative, explanations, spoken script and technical references. Technical density is retained in appendices rather than assumed in the first-time-reader story.

All 18 final Chinese pages were visually reviewed with the actual rendered page images by the review agent; the root reviewed all 19 final English page images. Figure visibility, glyphs, tables, page flow and headers/footers were checked. A detached source-only English page found during drafting was removed by shortening prose and adjusting the method figure; the final render has no such page. Fine figure footnotes require enlargement in Word; the standalone high-resolution figures are directly linked.

Native Word hyperlink relationships were inspected: both guides contain all 18 project-map destinations, with 20 unique external targets in total. Repository-relative target paths exist locally; Drive folder names/IDs were read back without altering sharing. Both final DOCX exports were uploaded to 03 Presentation, redownloaded and matched to local SHA-256 and Drive metadata. Verification does not imply every recipient has private W&B/Drive access or that all historical source timing is certified.

## December 2 — agreed authors and canonical repository

The team confirmed the author order in docs/TEAM_AUTHORS.md. Earlier author-order proposal wording is superseded. Maintained sources and project navigation use the transferred organization/repository; submitted historical documents and experiment attribution remain unchanged. The prior figure-label erratum is corrected in the maintained 20/30-minute MAE figure.
