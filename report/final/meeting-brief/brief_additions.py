"""Evidence-based contribution case and verified project navigation for both briefs."""
from brief_layout import *

PROJECT_LINKS = [
 ('GitHub — canonical project record', 'GitHub — 项目正式记录', 'https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting',
  'Versioned code, protocols, results and writing. Use main for the current shared version.', '代码、协议、结果与写作的版本记录；main是当前共享版本。'),
 ('Research Home — readable overview', 'Research Home — 项目概览', 'https://gs-fuse-research.twiggydonkey4.chatgpt.site',
  'Plain-language findings and experiment navigation. Access may require the authorized account; underlying records live on GitHub.', '通俗结论与实验导航；可能需要授权账号。底层记录在GitHub。'),
 ('W&B — research project', 'W&B — 训练与评估记录', 'https://wandb.ai/nicolely-carnegie-mellon-university/gs-fuse-research-reset',
  'Private training histories, configurations and small evidence artifacts. Some evaluation records were uploaded after execution; they are not live training runs.', '私有训练曲线、配置与小型证据附件。部分评估为执行后上传，不能当成实时训练记录。'),
 ('W&B — eight-date evaluation receipt', 'W&B — 八日评估记录', 'https://wandb.ai/nicolely-carnegie-mellon-university/gs-fuse-research-reset/runs/spxfwd26',
  'Post-execution frozen evaluation record; 34 values and seven files were cloud-verified. GitHub retains the verification receipt.', '事后上传的冻结评估；34项数值与7个文件已核验，云端核验凭据在GitHub。'),
 ('Team Drive — original shared folder', '团队Drive — 原始共享入口', 'https://drive.google.com/drive/folders/1wk171M-X-9pAUjA1pT6GajumQ7sYVjfw',
  'Existing team material and the Final Deliverables area. Historical files are preserved.', '团队既有材料与Final Deliverables入口；保留历史文件。'),
 ('Final Deliverables — December 2026', 'Final Deliverables — 2026年12月交付区', 'https://drive.google.com/drive/folders/1v_6YRYIvIV-2DZ-_5e-ZGJDFloa3uvZC',
  'Parent folder for the three destinations below. Drive stores exports and backups; GitHub remains the source of record.', '以下三个文件夹的总入口；Drive存导出稿和备份，GitHub保留正式版本记录。'),
 ('01 Results and Evidence', '01 Results and Evidence — 结果与证据', 'https://drive.google.com/drive/folders/1qpVCQDpEJmke26zNhrnBpYH3Vkd2dYmy',
  'Small, versioned aggregate evidence ZIPs: metrics, provenance and summaries. These archives do not contain all raw inputs, embedding caches or model weights.', '小型版本化证据ZIP：指标、来源与摘要；并非全部原始数据、嵌入缓存或模型权重备份。'),
 ('02 Paper and Figures', '02 Paper and Figures — 报告与图表', 'https://drive.google.com/drive/folders/1uMx3Myc-_OIIdsIVe2c6NAyr54UtRBzD',
  'Report and figure exports. Existing PDFs include earlier December 1 drafts; verify the date and use current GitHub sources for revisions.', '报告与图表导出；现有PDF包含12月1日旧草稿。核对日期，修改时以GitHub现行源文件为准。'),
 ('03 Presentation', '03 Presentation — 展示材料', 'https://drive.google.com/drive/folders/1gE2j360oEht0x4o85SQ7YgDwMeL754iN',
  'Presentation discussion documents and subsequent recording/deck exports. A discussion brief is not a submitted video.', '展示讨论稿及后续演示／录制导出；讨论稿不等于已提交视频。'),
 ('Current Word briefs and editable sources', '当前Word讨论稿及可修改源文件', 'https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/tree/main/report/final/meeting-brief',
  'Chinese and English DOCX, narration, history review and verification. Download a DOCX using GitHub’s raw/download control.', '中英文Word、口述稿、历史复核与核验记录；用GitHub下载按钮获取Word。'),
 ('Display figures — PNG, SVG and PDF', '展示图 — PNG、SVG与PDF', 'https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/tree/main/report/final/meeting-brief/figures',
  'Three matched, high-resolution figures for the talk. Captions retain units, cohorts and limitations.', '三张统一风格高清图；保留单位、样本范围和限制。'),
 ('Original 33-task plan and dispositions', '原33项计划与逐项验收', 'https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/main/docs/NEXT_PHASE_PLAN.md',
  'Acceptance criteria and evidence links. Current status is 30 bounded completions, two partial confirmations and one conditional non-applicability.', '验收条件与证据链接；当前为30项限定完成、2项确认部分完成、1项条件不适用。'),
 ('Results index', '全部结果索引', 'https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/main/results/README.md',
  'Find individual experiment families, controls and limitations without searching chats.', '直接查找各实验家族、对照与局限，无需翻聊天记录。'),
 ('Latest model protocol', '最新模型协议', 'https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/main/experiments/volatility-semantic-innovation-v1/README.md',
  'Inputs, model components, training, selection and refit rules for the final volatility/semantic package.', '最终波动率／语义方案的输入、组件、训练、选择及重拟合规则。'),
 ('Latest model results', '最新模型结果', 'https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/main/results/volatility-semantic-innovation-v1/summary.md',
  'Repeated-development scores, fitting/selection separation and uncertainty.', '重复使用开发集上的结果、拟合与选择差距及不确定性。'),
 ('Frozen eight-date conditional check', '冻结八日条件检查', 'https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/main/results/fed-spx-conditional-forward-2026-v1/summary.md',
  'New-period comparisons, independent metric recomputation and why strict confirmation remains incomplete.', '新时期比较、独立指标复算，以及严格确认仍未完成的原因。'),
 ('Whole-project history and attribution', '全项目历史与贡献依据', 'https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/main/report/final/meeting-brief/history-review.md',
  'Reproduction-to-redesign history, teammate credit and claim boundaries; includes the first-author discussion evidence.', '从复现到重设计的历史、团队贡献与主张边界；含第一作者讨论依据。'),
 ('Original GS-Fuse paper', 'GS-Fuse原论文', 'https://arxiv.org/html/2605.28520v1',
  'Prior work we reproduced and extended. Problems in our old split do not establish defects in every original-paper experiment.', '本项目复现与扩展的前作；我们旧划分的问题不代表原论文所有实验都有同样问题。'),
]

def project_links(lang):
 zh=lang=='zh'
 h('项目入口与文件夹用途' if zh else 'Project links and where each file belongs')
 p('先用GitHub查最新版本，用Research Home看结论，用W&B查运行记录，用Drive取交付稿。链接不包含访问密钥；W&B和Drive可能需要团队授权账号。文件夹名称与ID于2026年12月2日读取核对，未改变任何共享权限。' if zh else
   'Use GitHub for the latest version, Research Home for findings, W&B for recorded runs, and Drive for handoff exports. Links contain no access keys. Private destinations may require a team-authorized account. Folder names and IDs were read back on December 2, 2026; sharing permissions were not changed.')
 for i,(en,cn,url,note_en,note_cn) in enumerate(PROJECT_LINKS):
  if i==9:
   page();h('证据、方法与图表的直接链接' if zh else 'Direct links to methods, results and figures')
  q=p();link(q,cn if zh else en,url,True)
  q=p(note_cn if zh else note_en);q.paragraph_format.space_after=Pt(9)
 p('容量原则：只上传最终文稿和必要证据；原始行情、模型权重、嵌入缓存与临时渲染不重复同步。旧证据ZIP按其来源提交保留，不能因有ZIP就宣称完成全部大文件备份。' if zh else
   'Storage rule: upload final documents and essential evidence only. Do not duplicate raw market data, weights, embedding caches or temporary renders. Older ZIPs retain their source-version identity and are not complete model or raw-data backups.')

def contribution_case(lang):
 zh=lang=='zh'
 h('Nicole的研究主导贡献与已确认署名' if zh else 'Nicole’s research leadership and agreed authorship')
 p('Nicole Lyu主导的后期工作，将“给原模型增加文字模块”推进成一套可反驳、可复算的研究设计：先排除评估与训练路径的问题，再构造信息增量对照，最后要求冻结方法经受新时期检验。这是研究问题、方法和证据标准的系统重设计，贡献不依赖某一次模型是否取得正结果。' if zh else
   'Nicole Lyu led the later transition from adding text components to designing a falsifiable study: first audit evaluation and learning, then test whether text adds predictive information under controlled comparisons, and finally test frozen methods on later dates. This work spans scientific formulation, method design, validation and interpretation. Its contribution is the coherent research program and evidence, rather than a claim that one architecture succeeded.')
 table(['前期成果与保留贡献','当时尚未回答的问题','Nicole主导的推进'] if zh else ['Earlier team foundation','Question still open','Nicole-led addition'],[
  ('基线复现、MoE／Q-Former、缓存与追踪。','小幅分数差是否来自真实文字信息？旧价格窗口重复，部分移除文字的路径仍受文字影响。','集成无文字与配对内容对照、筛查文章日期、执行并核验严格划分结果。') if zh else
  ('Baseline reproduction, fusion variants, caches and tracking.','Did a small score gap reflect article content? Old windows overlapped; some nominal no-text paths remained text-conditioned.','Integrated explicit no-text and paired-content controls, screened article dates and verified chronological comparisons.'),
  ('团队收益任务设计、CNN／Fed数据与时钟工作。','价格学习是否充分？少量文本配对窗口能否代表全部价格历史？','建立全允许价格窗口训练；用合成信号、梯度和训练曲线诊断，再设计六终点Transformer与段落读取。') if zh else
  ('Team return-task design, CNN/Fed components and market-time alignment.','Was price learning adequately tested, and did text-paired windows cover the available price history?','Built dense-price training, synthetic and optimization diagnostics, a six-horizon Transformer and paragraph readers.'),
  ('已有融合结果及官方文字来源。','拟合改善能否迁移？缺失内容、历史可得性与重复开发会不会影响解释？','组织33项研究计划、语义残差及波动率设计；补查来源、修复附录，冻结并复算新八日结果。') if zh else
  ('Earlier fusion results and official text-source work.','Would fitting gains transfer, and could omissions, uncertain availability or reused development distort the conclusion?','Organized the 33-task program, semantic-residual/volatility design, appendix restoration and frozen eight-date check with independent recomputation.')
 ],[2.05,2.1,2.35])
 sub('团队贡献说明' if zh else 'Team contribution statement')
 p('“在团队完成初期复现与融合探索后，我主导了后期研究问题的重构、33项实验与审计体系、价格和文本方案的重新设计，以及最终验证和证据叙述。团队已确认由我担任第一作者；其他成员的原始贡献继续明确保留。”' if zh else
   '“After the team established the reproduction and early fusion experiments, I led the later research redesign, the 33-task experimental and audit program, the revised price/text methodology, and the synthesis of validation evidence. The team has agreed that I will be first author, while preserving full credit for everyone’s earlier work.”')
 p('团队已于2026年12月2日确认署名顺序：Yuening Lyu (Nicole)、Adaeze Ilodianya (Adaeze)、Ziyun Chen (Jessica)、Zhaohan Liu (Joye)。Adaeze设计R0–R3等早期对照；Zhaohan/Joye贡献融合、缓存与追踪；Ziyun/Jessica贡献Q-Former修复与官方Fed数据。AI参与代码、执行、分析与写作，应如实披露。提交数量或GPU资源投入不单独构成第一作者依据。' if zh else
   'The team has agreed the following author order as of December 2, 2026: Yuening Lyu (Nicole), Adaeze Ilodianya (Adaeze), Ziyun Chen (Jessica), Zhaohan Liu (Joye). Adaeze designed R0–R3 and early controls; Zhaohan/Joye contributed fusion, caching and tracking; Ziyun/Jessica contributed Q-Former repairs and official Fed data. AI-assisted implementation, execution, analysis and writing must be disclosed. Commit counts and compute provision alone do not establish first authorship.')
 source('贡献归属与具体PR依据' if zh else 'History and specific attribution evidence','report/final/meeting-brief/history-review.md')

if __name__=='__main__':
 (HERE/'project-links.json').write_text(json.dumps({'verified_date':'2026-12-02','links':[dict(label_en=en,label_zh=cn,url=url,purpose_en=ne,purpose_zh=nz) for en,cn,url,ne,nz in PROJECT_LINKS]},ensure_ascii=False,indent=2)+'\n')
