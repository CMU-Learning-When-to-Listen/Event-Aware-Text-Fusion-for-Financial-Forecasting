# Research decision brief

## 2026年12月2日：完整训练结果与下一步决策

较大的模型方案已经跑完：使用全部205,201个训练价格窗口、完整段落和显式文本变化分支。
在142篇重复开发样本中，价格误差为18.1184基点，相比保持当前价格的18.5251低约2.20%，
但按日期估计的区间仍跨过零。模型没有选中任何文本修正；这套方案不应被当作已经有效的文本预测器。
见[模型与对照的完整结果](../results/volatility-semantic-innovation-v1/summary.md)。

对320篇文本的[逐条证据回连](../results/fed-text-corpus-scope-v1/evidence-reconciliation.md)已经复核。
20篇季末会议纪要中的经济预测附录确有遗漏，已补充进入固定的配对实验。
补全后的模型能继续降低训练误差，但选择期仍选择零修正；最终配对预测核验正在执行。
其余124篇低匹配提示需要按内容解释，不应将排版差异直接计为缺失信息。
当前清单是28项限定验收完成、3项部分完成、2项条件任务未执行；未完成的实质问题是历史文本范围/时点、有效反事实以及独立时间段验证。

## 2026年12月1日：完整模型重设计和全训练期重训已完成

这次已运行完整的价格与文本联合设计，并完成205,201个价格窗口的重训和171篇公告的事件适配。
在149篇反复用于开发的公告上，主要价格／公告信息／文本路径的误差分别为18.296／20.358／20.192基点。
文本比公告信息少0.166基点，但两种按日期估计的误差区间都包含零；文本仍逊于价格参考。
两条价格路径相对“保持当前价格”和训练中位数也没有可靠优势。
因此，设计与训练已落实，预测收益仍未证实；这批结果不是独立验证。
见[完整重训结果与区间](../results/event-distribution-full-refit-v1/summary.md)。

[全部320篇文本的范围核对](../results/fed-text-corpus-scope-v1/summary.md)已完成：
存储文本、指纹与分块计数一致，但历史公告的具体可用时点和版本仍未完全认证。
近期31篇候选的时间审计与这320篇没有交集，不能移植证明。
33项清单仍为19项限定验收完成、11项部分完成、3项条件尚未满足；它不是研究成功比例。
当前优先交付可复核的结论、训练记录与限制，并按既定门槛核定独立确认条件，
不再从旧开发集反复挑选有利方案。以下段落保留先前检查点的判断与范围。

## 2026年12月1日：补足训练后，主要问题转向泛化

价格参考已沿同一条优化轨迹完成原定60轮、4,260次更新。第25到60轮之间，训练
MAE从12.445185降至11.659571bp，但2016–2017选择期MAE从6.609677升至6.676368bp；
完整轨迹中的最佳选择仍是第25轮。因此，继续优化确实能改善拟合，但这次没有改善
后期预测。该结果支持使用第25轮权重继续研究，不能据此证明优化已全局收敛。
见[完整续训证据](../results/calendar-full-schedule-v1/summary.md)。

修正文本处理的配对实验也已经完成：相同171份训练文档的类别探针结果有升有降，
没有统一改善；在旧价格表示上的十个读取头方案均选择零更新参考。下一步使用
上述价格权重及匹配的输入重新检验文本的实验也已完成：价格校准头选中125次更新，
后期事件MAE为13.823500bp；两种文本头和两种公告信息头均选中零更新，MAE为
13.886058bp。文本拟合误差显著下降，后期预测仍未改善。价格校准的小幅优势也没有
清晰的统计支持。见[新价格表示上的对照](../results/fed-dec-reader-train-v1/summary.md)。
这仍是开发实验，不是独立确认。

本批次已通过远程作业执行，不依赖桌面持续连接。主研究问题仍未得到肯定答案；
独立确认数据和有用的非零文本候选仍是关键缺口。

后续还绕过了向量读头，直接提取可核对的政策数值，并用精确求解的小模型检验：
两组在早期选中相同的强正则化，后期误差为14.050743bp和14.063282bp，加入政策字段
仍未改善。该结果受限于目前的字段、样本和模型，不能推成“文字无用”，但也不支持
继续把问题只归因于文本编码或更新次数。见[政策字段对照](../results/fed-parsed-policy-return-v1/summary.md)。

## 2026年11月30日：固定价格训练已完成，仍没有实质性预测优势

七组预先规定的批量、学习率和损失方案已在同一份固定输入上完成。根据选择期锁定的
MAE方案，在之后的开发期误差为10.433961bp；新训练参考为10.435478，训练中位数
为10.439788，Persistence为10.449489。相对训练中位数只降低约0.056%，不能据此
宣称有效的时间外预测优势。这不是独立确认，当前包也没有新的配对置信区间。

这轮补齐了真实训练和日志证据：小批量方案完成1,065–1,349次更新；完整批量方案
只有24/29次，不能称其已充分收敛。继续训练能降低部分训练误差，但选择期误差反而
上升。因此不优先扩大批量或深度搜索；下一项是相同硬件上的文本处理对照。
完整数值、停止规则、梯度与曲线见[价格结果](../results/calendar-optimization-colab-v1/analysis.md)。

代码、运行日志和权重分别可从GitHub及私有W&B定位；启动证据包已在Drive逐字节回读
核验。完整结果的发布和报告更新正在完成。主研究目标仍未实现，文本价值与独立确认
均保持待验收。

## 2026年11月29日深夜：数据检查与评估准备继续推进

整日SPY报价已下载并完成[质量检查](../results/taq-full-session-quality-v1/summary.md)：
按预先规定的规则，38个候选历史与未来端点窗口中37个可用；开盘未知状态导致一个
窗口被排除。独立复核一致。这说明数据接入路径可用于后续开发，不代表预测改善，
也尚未组成与文本配对的独立确认集。

[31份官方文本审计](../results/fed-text-version-information-v1/summary.md)中，15份声明
均能解析利率区间及方向。找到并核验了一份发布当天的纪要快照，正文归一化后与
当前版本一致；抓取晚于发布10分08秒，不能证明五分钟决策前的版本，其余30份仍未
核验历史快照。[最终评估门禁](CONFIRMATION_EVALUATION_RULES.md)已经实现，但候选、
独立样本和实际确认尚未就绪。

还补齐了训练输入的固定与检查路径。由于历史参考的训练标签原始字节未找到，下一轮
七个固定方案（包括参考组）会从同一份新缓存重新训练，避免把未核定的旧参考混入。
CPU预检通过，仍需GPU及执行环境验收。两份先前待补传的汇总备份已在学校Drive核验
上传完成；报告草稿和可重生成的证据表已更新。主问题的答案仍未成立：**尚无可靠的
文本预测收益证据**。任务清单仍是13项限定完成、14项部分完成、6项未执行。

## 2026年11月29日晚：没有等GPU，继续完成价格参考和确认来源核查

已完成两个新的价格对照：[更长历史的Ridge](../results/calendar-multiscale-reference-v1/summary.md)
与[小型预训练模型的CPU推理](../results/pretrained-price-reference-v1/summary.md)。前者只在
部分时期小幅改善自身对照，后者使用更长历史时三个时期均改善，但仍未超过简单基线。
这说明延长历史和使用通用预训练模型均没有直接解决当前任务；不能由此推断市场永远
不可预测，也不能把输入不同、预训练历史未知的比较归因于某一个组件。

数据来源方面，已接手并修正WRDS查询，成功下载包含报价数值的五分钟样本，完成顺序、
字段和保守状态转换检查；后续完整时段接入仍未完成。同时已逐条核实31条较新FOMC
声明和会议纪要的官方发布日期与时间，其中24条晚于所用文本编码器相关文件的公开
版本日期。这些仍是候选：尚未确认发布当天的文本版本和对应行情窗口，不能称独立
测试集。原始报价和文本保持私有，用户无需重复手工勾选。

当前判断保持不变：尚无可靠的文本预测收益。接下来按已固定的顺序完成来源接入、价格
训练验收、修正文本编码的同条件比较，再决定最终确认。不能再以换网络或换任务回避
主问题。C02/C04限定验收完成后，清单为13项完成、14项部分完成、6项未执行；这不是
研究成功率。

## 2026年11月29日：修复文本编码，但尚无新的预测改善证据

不等待GPU，本轮已完成两项真实CPU训练对照：[简单词汇参考](../results/fed-lexical-reference-v1/summary.md)
和[与绝对误差目标一致的线性读头](../results/fed-convex-mae-reference-v1/summary.md)。
在固定三段训练期交叉验证与选参下，两者均未改善价格加事件信息参考。
后者72个解均通过独立优化证书，所以该固定线性方案的失败不能归咎于未充分求解；
这不代表神经网络训练已经验收，也不是独立的文本无效结论。

还修复了待跑价格比较缺少候选和权重核对的问题。真实CPU预检进一步发现跨运行环境
的数值指纹差异：已保存的选择期标签最大差仅约1.42×10⁻¹⁴bp，但训练期原数组
尚未找到，不能宣称已逐项核对，当前保留严格门禁。

查明此前的文本编码跳过了所用模型默认的结尾标记，因而旧结果检验的是自定义编码方式。
已修复输入路径并冻结独立缓存协议；小型合成对照确认表示会改变，不能据此推断市场预测
改善。已完成实验的数字保留，相关记录补充这一限制。见[输入检查](../results/qwen-input-policy-probe-v1/summary.md)。

保存预测的整日期删除检查表明，小幅文本变化收益的大小较集中于少数日期，且按年份
和公告类型的改善方向不一致。这是重复使用开发集的诊断，不能据此挑选有利子集。

学校行情访问已通过实际2025年SPY成交样本导出验证，但最终更正状态可能含事后信息。
随后手工报价试取缺少报价字段，并跨了预期之外的日期范围，尚未形成可用报价样本。
这条补数路线用于后续独立确认，不能直接解决当前预测能力问题；反复要求用户导出
成本过高，因此**暂停手工WRDS补数，优先已有数据的诊断和固定实验准备**。已有文件
私有保留，不要求用户继续操作。

当前仍未证明文本能提高未来收益预测。资源恢复后执行预定价格训练验收及修正编码的
配对比较；候选通过开发验收后再推进独立确认来源，不把新来源当成现在工作的阻塞。
独立确认要求仍保留，也不以风险分支替代主收益预测目标。

## 2026年11月28日：离最初目标还有多远

本轮新增判断：[训练期样本精度与补数来源核查](../results/fed-event-precision-v1/summary.md)
已完成。对已固定的简单文本方案，现有样本辨别小幅改善的能力偏弱，且明显依赖方案和
时期。因此保留当前数据作开发与失败诊断，优先核实新增数据，停止继续堆叠读取头。
这不代表所有模型都做不到，也不代表文本已经被证明无效。

旧金山联储的公开数据覆盖公告前后整段市场反应，不能直接替代“读完文本后预测未来”
的目标。更可行的补数路径是学校已有的分钟行情资源：CMU列有WRDS/TAQ访问入口，
个人权限和年份范围尚待核实。已准备一个交易日的最小试取方案；先检查来源和时钟，
再决定新增数据范围及独立确认方案。没有购买数据，也没有把ETF代理当成原指数结果。

**尚未证明“加入文本能让未来价格预测更准确”。项目当前处于诊断收尾和实验重设阶段，
还没有通过有效预测与独立确认两道关键验收。** 已完成的修复和排查有价值，但不能把
实验数量、代码完成或发布记录当作核心研究成功。

原目标仍然是：建立信息时点正确、训练充分、能够识别文本增量价值的预测系统，并在
时间外数据上验证。收益预测仍是主问题；风险或波动预测的独立进展不能替换它。

| 原计划阶段 | 实质进展 | 还缺什么 |
| --- | --- | --- |
| A：任务与数据 | 找到并修复了交易日历、价格历史窗口等真实问题；厘清了数据是一条指数序列。 | 部分时点约定仍待外部证实；现有事件能检验多大改善尚未量化。 |
| B：训练机制 | 已确认价格和文本的学习路径能够工作，并做过修正后的对照。 | 价格预测的训练方案比较尚未执行，不能宣布“已经训练充分”。 |
| C：价格信息 | 多类方法和多个历史时期都已比较，尚无稳定、实用的收益预测优势。 | 完成预定训练优化，才能判断现有价格参考是否足够强。 |
| D：文本信息 | 已减少截断问题，比较文本、事件类型和前次公告变化；尚无可靠文本收益。 | 独立事件较少；是否包含有用新增信息、检验精度是否足够仍待判断。 |
| E：联合预测 | 已试直接联合读取和注意力读取；能拟合过去，却未得到可用的后期改善。 | 有依据的最终比较尚未形成，不能把单个失败方案解释成文本无用。 |
| F：确认与交付 | 已发现原预留数据与旧实验的行情重叠；已完成实验的证据已留存。 | 尚无足够、经核定的独立确认样本；最终报告未完成。 |

重新逐项验收后，33项中12项完成了限定范围的验收、14项部分完成、7项尚未执行。
这是任务覆盖，不能折算成项目成功率或剩余工期。最关键的研究验收仍未通过。
部分任务本来就有前置条件，例如解冻更大网络、做内容干预或讨论交易收益，不能为了
把清单勾满而执行。

**目前不能归因于一个已经查明的根因。** 确定存在的数据缺陷已经修正；优化是否充分
仍未验收；文本样本和新增信息是否足够仍待测量；最终确认数据也存在真实缺口。
最近的读取头试验说明“能够记住过去”与“能够改善后期预测”是两件事。它不足以证明
所有合理训练方法均已失败，也不足以认定文本本身没有价值。

对已有结果的精度复核也显示，目前还分不清“没有改善”和“存在小幅改善”。以同一
价格与事件信息参考为基准，全文和文本变化两种比较的10日期块区间换算为相对改善后，
分别约为[-3.80%,2.41%]和[-0.33%,1.15%]，都同时包括零和计划中的暂定1%改善目标。
这些是已反复使用的开发/验证证据，不能用作独立确认，也不能仅凭此断言数据本身必然
不足。下一步需要在明确假设下做训练期的精度规划，并核定独立确认来源。

下一轮由研究代理负责推进以下决策，不等待Nicole逐项指定：

1. **先解决实验是否能回答问题。** 不依赖GPU，核算事件集中度和检验精度，核查现有
   扩展数据的证据及可用独立时间段。若现有数据不支持有意义的检验，提出有来源依据的
   数据或任务调整，并说明代价。不能把“窗口很多”当作“独立新闻很多”。
2. **补齐价格训练验收。** 资源恢复后执行已准备的有限训练方案比较，按开发期证据
   选方案，不再重复加深网络。资源恢复并不自动解决文本与最终验证的数据问题。
3. **有依据后才做最终联合比较。** 与同条件的价格和事件信息参考比较，锁定方案，
   再用核定的独立数据确认。若没有可靠改善，报告可被证据支持的边界，不包装成成功。

停止继续增加读取头复杂度、重复深度搜索和在旧验证集上反复挑选结果。继续完成无GPU
的数据/评估决策及已计划的训练验收。未来给Nicole的进度说明以“离目标多远、证据改变
了什么判断、最大风险、下一项决策”为主；技术细节保存在下列证据中。

证据：[当前33项计划](NEXT_PHASE_PLAN.md)、
[数据与验证暴露审计](../results/research-reset-audit-v1/README.md)、
[修正价格窗口的比较](../results/calendar-clock-pair-v1/summary.md)、
[多时期价格比较](../results/calendar-price-expanding-v1/summary.md)、
[文本参考比较](../results/fed-price-text-references-v1/summary.md)、
[非线性联合读取结果](../results/fed-joint-reader-pilot-v1/summary.md)。

以下保留11月18日会议记录，作为历史背景，不作为当前行动清单。

## November 18 group meeting

**Both price-only comparisons are complete.** At the main 140-bar forecast
length, the news-trained models cut error by **12.5%** and **26.2%** versus
the separately trained price-only references. The simple rule of carrying the
last prices forward then beat those news-trained models by **8.2%** and
**18.2%**. It had the lowest error at every forecast length for both seeds.
Correct and shuffled articles still gave nearly identical results. The
evidence supports a difference between the training packages. It leaves the
incremental value of the particular article unestablished.
[Side-by-side figure and result](../results/screened-price-only-v1/summary.md)

**Adaeze’s first three return runs are complete.** Changing direction loss
and the gate target hardly moved overall error, which stayed near 81 basis
points. A zero-return forecast scored 80.49 basis points on the same examples.
R3 and Adaeze’s paired article checks were still queued at the final Delta
check. Keep the result descriptive until those checks are available.
[Aligned return evidence](../results/screened-return-r0-r2-v1/summary.md)

**Recommended team decision.** Put the simple baselines and the shuffled
control in the main paper table. After Adaeze’s queued controls come back,
use a small article model to see whether the text carries information beyond
prices and event type. This will help decide whether to revisit fusion or
focus on how the stories were timed and selected.

The sections below record the comparison design and the evidence that
motivated it.

## Established findings

| Evidence | What it establishes | Scope |
| --- | --- | --- |
| Nicole's [seed 0](../results/screened-price-v1/summary.md) and [seed 1](../results/screened-price-seed1-v1/summary.md) | Both full screened price runs found almost the same error with matched and shuffled articles at 35, 70 and 140 bars. At 140 bars the relative gains were −0.0006% (95% interval −0.0277% to +0.0234%) and +0.0085% (−0.0061% to +0.0244%). | Same 2,236 S&P 500 test events and 845 dates, three shuffles per checkpoint. The intervals describe each trained model and do not measure variability over training seeds. |
| Same price checkpoints, [seed 0 controls](../results/screened-price-v1/metrics.csv) and [seed 1 controls](../results/screened-price-seed1-v1/metrics.csv) | Zeroing article tokens lowered measured error at all three horizons for both seeds. Bypassing fusion lowered error further, with intervals favoring bypass except at 140 bars for seed 0. | Both interventions change what an already trained model receives. Bypass also changes its computation. Neither measures the performance of independent text-free training. |
| [Volatility subgroup analysis](../results/price-volatility-v1/summary.md) | At 140 bars, matched versus shuffled gain was about −0.0009% in the high prior-volatility group (1,018 reports, 382 dates). Intervals cross zero at every horizon and subgroup under 5-, 10-, 20- and 40-date blocks. | Exploratory, seed 0 only. Price movement before the forecast does not identify a fresh news surprise. |
| Adaeze's [earlier text controls](../analysis/text_value/MEETING_BRIEF.md) and [R0–R3 launch record](updates/2026-11-17-adaeze-r0-r3-launch.md) | Historically, 98.1% of the observed overall real-vs-no-text price-error improvement survived shuffling. On frozen C1, the return campaign's 16-training-event smoke and reload finished, and full training and paired evaluations were submitted. Adaeze’s R0–R2 full runs later completed with nearly identical test return error, around 81 basis points. [Owner result handoff](updates/2026-11-18-adaeze-r0-r2-results.md) | The historical control's article-free implementation is unverified. The eight-event return evaluation checked execution. The November 18 scheduler check confirmed R0–R2 completion. R3 and the article controls were still pending at that check. |
| Jessica's [fixed-mask rerun](../analysis/qformer_padding/PADDING_FIX_OLD_SPLIT_RERUN.md) and Joye's [MoE diagnostics](../figures/interpretability/interpretability_moe.json) | The Q-Former mask fix took attention on padding from 34% to 0% while test MSE moved from 6.33 to 6.32 × 10⁻⁴. Joye's 200-example diagnostic showed category-dependent routing, with mean expert text weights about 0.497–0.536. | Both are historical. Jessica's before/after used an older split, unfixed seeds and different machines. The routing plot does not show whether article meaning improved accuracy. No screened MoE result was located. |

The frozen C1 audit found zero shared price bars between splits and removed 883
articles with suspect dates. Publication times for retained articles, the price
clock convention, and whether each story was available at the forecast start
remain unresolved. [Article-date audit](../analysis/text_value/ARTICLE_DATE_AUDIT.md)

### Last observed prices beat the first news model

A CPU check reused the hash-verified seed-0 predictions and repeated each
channel's last observed value (open, high, low and close) across the forecast.
Both sides used the same 2,236 examples, 845 dates, training-standardized
units and price targets. Lower mean squared error is better.

| Forecast length | News model MSE | Last-price MSE | Lower error with last price (95% interval) |
| --- | ---: | ---: | ---: |
| 35 bars | 0.006834 | 0.005412 | 20.81% (14.83% to 27.84%) |
| 70 bars | 0.007559 | 0.006362 | 15.85% (10.41% to 21.97%) |
| 140 bars | 0.011376 | 0.010442 | 8.21% (4.51% to 12.33%) |

The paired intervals use 1,000 resamples of 20 consecutive event dates. The
conclusion also holds at block lengths of 5, 10 and 40 dates. In the same
archive, swapping the article did change forecasts, but the root mean squared
change was only 0.37–0.47% of the model's forecast RMSE across horizons. The
three shuffles used later-date donors for about 49% of events each. The
baseline result and prediction-change check are conditional on seed 0.
[Reproduction command and provenance](../results/screened-price-v1/persistence.md)

## What the current experiments answer

- **Did the trained price model benefit from the particular article it
  received?** The same-checkpoint shuffle is a direct diagnostic. The answer
  on average was no detectable gain in price-path MSE under this shuffle
  policy. Random swaps can retain broad topic, style or macro regime and can
  draw from the future. The small forecast changes show how little the output
  moved under those swaps.
- **Would training with articles beat training on prices alone?** The
  last-price forecast is a useful operational reference. A matched,
  independently trained price-only model is still missing. The early
  implementation's so-called TS-only features could contain text. Both
  screened price runs used commit
  [bb09396](https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/bb09396881cc92c5e654c4210944ce5c6da17ced/model/gs_fuse.py#L1064),
  which already computes the gate target from price features before text
  attention. Its internal strict branch still shares a decoder trained with
  articles. The historical implementation issue cannot explain these newer
  results by itself. The original GS-Fuse paper's Table 4 likewise compares
  the full system with its internal time-series branch. [GS-Fuse, §6.5](https://arxiv.org/html/2605.28520#S6.SS5)
- **Do the return changes make text useful?** R0→R1 changes direction
  supervision, R1→R2 changes gate supervision, and R2→R3 adds the learned
  last-value shortcut. Adjacent scores tell us which changes help the return
  model overall. The matched-versus-shuffled gap within each version, and
  the paired change in that gap between adjacent versions, can test whether a
  change improves use of the particular article. Once artifacts arrive, use
  the same event IDs and endpoint close-return error and direction, with a
  zero-return and always-up reference as appropriate. Price versus R3 changes
  the target and training together. Convert both to endpoint close returns
  with the same last input close for any package comparison.

## Plausible explanations

- **The story may be late, repetitive or about a different move.** Date
  conflicts are documented. A recap may describe a move already present in the
  35 input bars, and a dated story may still have arrived after the supposed
  forecast start. Research on high-frequency macro releases finds responses to
  surprises and differences across market conditions. Financial text pairing
  work also suggests that relevance and curation can matter. These results
  motivate verifying the clock and the text, with no inference about how often
  either issue occurs in our sample. [Andersen et al.](https://www.federalreserve.gov/pubs/ifdp/2006/871/default.htm)
  [Boudoukh et al.](https://www.nber.org/papers/w18725)
  [FinTexTS preprint](https://arxiv.org/abs/2603.02702)
- **The model may be better at using recent prices than article details.** A
  raw price residual gives it a direct price path. Its gate is supervised
  using comparison-branch losses, so the gate can learn which branch generally
  helps without learning which article matters. The small swap effect, bypass
  results and historical routing/mask diagnostics are consistent with this
  explanation. Replacing one architecture could change general accuracy even
  when content use stays flat. [Wang, Tran and Feiszli](https://arxiv.org/abs/1905.12681)
  [Sridhar et al., Time-MMD audit preprint](https://arxiv.org/html/2608.22321)
- **A price-path score can miss a brief or direction-specific effect.** The
  current score averages squared error over four channels and all steps up to
  each horizon. A short move or a rare release type may contribute little to
  that average. The volatility analysis lowers confidence in a simple
  high-volatility explanation. Verified timing, predeclared event groups and
  return endpoints address a different question. A result near zero with tight
  bounds would still be specific to the data, target and tested models.

## Three proposed experiments

### 1. Train the same price forecaster without articles

**What it teaches.** Whether the news-trained system improves over a capable
model trained entirely on prices, and whether either beats the last-price rule.

**What changes.** Add an independent price-only training path from the price
pretraining used for the corresponding seed, if that stage's checkpoint can
be verified. Use the same price backbone, decoder and raw residual. Train the
price decoder on the same event windows with the price regression objective.
The article warm-up and text/fusion objectives are inapplicable to this path.
Match eligible event-forecast updates and document the stage and parameter
differences. This compares two training packages.

**Fair comparison.** Pair with existing matched-news checkpoints in seeds 0
and 1. Hold the frozen snapshot, scaler, price task, windowing, applicable
hyperparameters, batch size and hardware/precision fixed. Use the original
price checkpoint selection rule of lowest validation MSE. Score the original 2,236 test IDs in the same order. Include last-price
persistence and the existing shuffled and bypass diagnostics. Prespecify
140-bar prefix OHLC MSE as primary, 35 and 70 bars and endpoint close-return MAE
and direction as secondary. Show paired date-block intervals for each seed and
the variation between seeds. As a proposed paper threshold, use a 1% relative
MSE gain agreed before scoring. An interval that still includes a worthwhile
gain leaves that question open. If text beats the trained comparator while
real and shuffled stay tied, the performance gain cannot be assigned to
article matching. [Wang, Tran and Feiszli](https://arxiv.org/abs/1905.12681)
[Diebold and Mariano on dependent forecast errors](https://users.ssc.wisc.edu/~behansen/718/DieboldMariano1995.pdf)

### 2. Give the article a simpler way to help

**What it teaches.** Whether useful article information is available to a
simple model even though GS-Fuse barely responds to swaps.

**What changes.** On frozen C1, fit a small regularized regression for the
35-bar endpoint close return. Start with lagged price features and a
metadata-only version that also knows the calendar and recorded event type.
Add frozen, pooled article embeddings to the same feature set. Reuse verified
embeddings if available. Fit a twin with reassigned embeddings as a negative
control using within-split donors. Also rescore the matched-embedding model
with reassigned embeddings at test time. Keep event rows and all price/calendar features fixed.

**Fair comparison.** Choose preprocessing and regularization on training and
validation only. Use seeded different-date donors from the same event type and
period for the content comparison, excluding exact and near duplicates with a
train-defined rule. Use past-only assigned dates when timing allows and label
unknown-time shuffles as diagnostic. Compare every arm on the same eligible
test IDs and report donor coverage and fallback exclusions. Better MAE for
matched text over both metadata and reassigned text would motivate fixing
fusion or training. A tie leaves weak signal, timing and inadequate encoding
plausible. A later matched R3 architecture test should first earn its case
here or in Adaeze's own controls. [Sridhar et al.](https://arxiv.org/html/2608.22321)
[Andrews and Mengaldo, text-information preprint](https://arxiv.org/abs/2609.11282)

### 3. Check fresh news at the moment it can actually be read

**What it teaches.** Whether poor timing and averaging across long price paths
could be hiding a short-lived benefit.

**What changes.** First audit a prespecified source-backed set of screened
events, starting with scheduled releases. Verify the actual article's first
availability and the market bar clock. Official announcement time alone
cannot verify when third-party stories were published. Tag recaps using a
rule written before looking at price outcomes. If enough dates can be
verified, freeze an audited subset and a clock starting at the first
tradable forecast origin after the article is available. Use only price bars
that had finished by that origin. Log exclusions and re-audit window
boundaries. This is a new proposed audit and comparison. The previously
canceled eight-announcement GPU comparison remains canceled.

**Fair comparison.** Use identical post-availability forecast windows for
matched articles, earlier same-type nonduplicate donors, and a price-only
reference. Compare those same arms at the existing assumed origin on the
same subset only as a labeled timing sensitivity. At the verified origin,
predeclare a short close-return endpoint (first five available bars, with
35 and 140 as context), compare paired MAE and direction, and report event
and date counts. Improvement concentrated at the verified short endpoint
would support dilution or misalignment. With too few verified dates, report
coverage and uncertainty as an audit rather than a model conclusion. Use
release differences versus contemporaneous consensus only where that
expectation is independently available. [Andersen et al.](https://www.federalreserve.gov/pubs/ifdp/2006/871/default.htm)

## Recommended overnight batch

1. **Start with the existing evidence.** Collect Adaeze's completed full and
   paired outputs if available. Check split, snapshot, checkpoint and event
   IDs, then extract the adjacent R0–R3 changes and within-run text gains.
   Reuse the existing saved predictions and record any outstanding artifacts.
2. **Use the two GPU slots for experiment 1, one single-H200 chain for each of
   seeds 0 and 1.** Reuse the existing multimodal checkpoints. Before launch, verify an independently text-free config, initial
   checkpoint provenance, and a smoke that covers the relevant stages,
   save/reload and matched evaluation. If both references are ready, run
   both seeds. If only one is ready, run that seed when authorized and use the
   remaining time for the CPU probe or timestamp audit. If neither reference
   passes its checks, keep the window for those CPU tasks and owner-result
   collection. Freeze configs and
   selection rules before test scoring. The previous full price chain took
   about 42 minutes of GPU execution before smoke/setup/queue overhead. For
   planning, allow up to two allocated GPU hours per proposed seed chain within
   the approved overnight window. This is a cap proposal, not a measured
   runtime. Confirm scheduling and the budget before launch.
3. **Morning decision.** Read the paired results against both references. If
   news gains are absent but the simple text readout helps, investigate the
   fusion/training bottleneck. If timing coverage is good, prioritize the
   verified short-horizon test. Leave Q-Former and MoE extensions behind a
   matching screened R3 reference and the respective owners' evidence.

Nicole approved the price-only batch for November 18. Both runs and their evaluation are complete. [Verified results](../results/screened-price-only-v1/summary.md)
