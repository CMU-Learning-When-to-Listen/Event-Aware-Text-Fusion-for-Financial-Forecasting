"""Create the evidence-linked meeting brief; this is not the final course report."""
from pathlib import Path
import json,re
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).parent
BASE='https://github.com/DaezeI/11785-GS-Fuse-Submission-Public/blob/main/'
d=Document();sec=d.sections[0];sec.page_width=Inches(8.5);sec.page_height=Inches(11)
for k in ('top_margin','bottom_margin','left_margin','right_margin'):setattr(sec,k,Inches(1))
for st in d.styles:
 if st.type==1 or st.type==2:
  st.font.name='Times New Roman';st.font.size=Pt(12);st.font.color.rgb=RGBColor(0,0,0)
  rf=st.element.get_or_add_rPr();fonts=rf.find(qn('w:rFonts'))
  if fonts is None:fonts=OxmlElement('w:rFonts');rf.insert(0,fonts)
  for a in ('ascii','hAnsi','cs'):fonts.set(qn('w:'+a),'Times New Roman')
  fonts.set(qn('w:eastAsia'),'Songti SC')
  for a in ('asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme'):fonts.attrib.pop(qn('w:'+a),None)
# Prevent CJK grid snapping from expanding ordinary 1.1 line spacing.
for st in d.styles:
 if st.type==1:
  pp=st.element.get_or_add_pPr();sn=OxmlElement('w:snapToGrid');sn.set(qn('w:val'),'0');pp.append(sn)
for grid in sec._sectPr.findall(qn('w:docGrid')):sec._sectPr.remove(grid)
normal=d.styles['Normal'];normal.paragraph_format.line_spacing=Pt(16);normal.paragraph_format.space_after=Pt(6)
for name,size in [('Title',18),('Heading 1',15),('Heading 2',13)]:
 d.styles[name].font.size=Pt(size);d.styles[name].font.bold=True;d.styles[name].paragraph_format.keep_with_next=True;d.styles[name].paragraph_format.line_spacing=Pt(size+5)
for b in d.styles['Title'].element.xpath('./w:pPr/w:pBdr/w:bottom'):b.set(qn('w:val'),'nil')
d.styles['Heading 1'].paragraph_format.space_before=Pt(12)
d.core_properties.title='GS-Fuse presentation discussion brief';d.core_properties.subject='Five-minute video plan and evidence for the final report';d.core_properties.author='CMU 11-785 Team 23';d.core_properties.keywords='GS-Fuse, reproducibility, presentation, evidence'
def p(text='',style=None):return d.add_paragraph(text,style)
pending_break=False
def h(text):
 global pending_break
 q=d.add_heading(text,1)
 if pending_break:q.paragraph_format.page_break_before=True;pending_break=False
 return q
def link(par,label,path,absolute=False):
 rel=par.part.relate_to(path if absolute else BASE+path,RT.HYPERLINK,is_external=True);e=OxmlElement('w:hyperlink');e.set(qn('r:id'),rel);r=OxmlElement('w:r');pr=OxmlElement('w:rPr');c=OxmlElement('w:color');c.set(qn('w:val'),'175A91');pr.append(c);u=OxmlElement('w:u');u.set(qn('w:val'),'single');pr.append(u);r.append(pr);t=OxmlElement('w:t');t.text=label;r.append(t);e.append(r);par._p.append(e)
def source(label,path):
 q=p();q.paragraph_format.space_after=Pt(4);q.add_run('证据：').italic=True;link(q,label,path)
def bullet(text):return p(text,'List Bullet')
def table(head,rows,widths=None):
 t=d.add_table(rows=1, cols=len(head));t.autofit=False
 if widths:
  for c,w in zip(t.columns,widths):c.width=Inches(w)
 for c,text in zip(t.rows[0].cells,head):c.text=text
 for row in rows:
  cells=t.add_row().cells
  for c,text in zip(cells,row):c.text=str(text)
 for i,row in enumerate(t.rows):
  for c in row.cells:
   if widths:
    for j,w in enumerate(widths):row.cells[j].width=Inches(w)
   pr=c._tc.get_or_add_tcPr();b=OxmlElement('w:tcBorders')
   for edge in ('top','left','bottom','right'):
    z=OxmlElement('w:'+edge);z.set(qn('w:val'),'single');z.set(qn('w:sz'),'4');z.set(qn('w:color'),'D9D9D9');b.append(z)
   pr.append(b)
   if i==0:
    sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'E9EEF4');pr.append(sh)
   for q in c.paragraphs:
    q.paragraph_format.space_after=Pt(4);q.paragraph_format.space_before=Pt(3)
    for r in q.runs:r.font.size=Pt(11);r.bold=i==0
  tr=row._tr.get_or_add_trPr();no=OxmlElement('w:cantSplit');tr.append(no)
  if i==0:rep=OxmlElement('w:tblHeader');tr.append(rep)
 return t
def fig(name,caption):
 d.add_picture(str(HERE/'figures'/name),width=Inches(6.5));ip=d.paragraphs[-1];ip.paragraph_format.line_spacing=1.0;ip.paragraph_format.keep_with_next=True;q=p(caption);q.paragraph_format.keep_with_next=False
 for r in q.runs:r.font.size=Pt(10)
def page():
 global pending_break
 pending_break=True
fp=sec.footer.paragraphs[0];fp.alignment=1;r=fp.add_run('Team 23  /  Discussion brief  /  ');r.font.size=Pt(10);field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');fp._p.append(field)
# 1. Client/meeting orientation.
p('GS-Fuse 展示讨论稿','Title');p('Learning When to Listen: Event-Aware Text Fusion for Financial Forecasting')
p('CMU 11-785，Team 23\nAdaeze Ilodianya、Zhaohan Liu、Ziyun Chen、Nicole Lyu\n证据截至 2026年12月2日；供组会决定五分钟视频的内容与分工。')
h('建议讲什么故事')
p('我们从一个直观问题出发：经济公告的文字，能否帮助预测最近价格还没有透露的市场变化？最初复现 GS-Fuse，并尝试更有选择性的文字融合；随后发现原评估中的价格窗口重复，转而重建对照、检查训练与信息时点，再设计更有针对性的价格和文本系统。')
p('目前最扎实的成果是可复现的评估修正与受控诊断。我们还没有证明文字能稳定提高未来收益预测准确率；较复杂的系统能够拟合训练数据，但改善未稳定迁移到后来时期。这个结论有范围，不能扩展成“文本无用”或“原论文所有结论错误”。')
source('全项目历史复核与主张边界','report/final/meeting-brief/history-review.md')
p('开场建议：先用一个公告与价格预测的例子说明问题，再展示为什么我们改变了实验设计。以研究问题和证据串联工作，不按33项任务逐条念，也不以尝试数量代替研究贡献。')
h('可以支持的三项贡献')
for s in ['复现并扩展 GS-Fuse：实现与检查门控、MoE、Q-Former，以及缓存、基线和运行记录。','识别我们旧划分的严重窗口重复，建立更严格的时间划分与同样本价格／文本对照。','用充分训练、合成信号、内容干预和冻结的新时期检查，区分“系统能学习”与“能预测后来数据”；留下明确的负面发现和有限的新线索。']:bullet(s)
h('33项清单与研究成功要分开')
p('30项已完成限定验收；F01与F02的严格独立确认仍部分完成；F03因没有可执行交易条件而不适用。已准备的GPU实验均已结束。新八日检查已执行，但不能报成33/33或严格确认成功。D01完成的是报告未知项的来源审计，历史版本仍未全面认证；E05完成的是有限内容诊断，不是语义理解证明。')
source('原33项及逐项验收','docs/NEXT_PHASE_PLAN.md')
p('视频提交：2026年12月4日（周五）18:00 EST。最长5分钟，建议录成4:45左右并实际计时。下文包含可删改的英语讲稿、图表与期末报告证据映射，不替代正式报告。')
page()
# 2. Whole-team history.
h('从中期到现在：问题如何变得更严格')
p('中期的 Abstract 和 Introduction 以“何时信任公告文字”为核心，并已明确承认90.7%的旧测试事件共享训练价格窗口。它不是一份已证明泛化的成功报告。这里保留同一个研究问题，同时提高证据标准。来源：已提交中期报告第1–2页。')
table(['阶段','实际工作','应当怎样解释'],[
('10月，复现','GS-Fuse三阶段基线；MoE与Q-Former；缓存、路由及注意力诊断。','完成复现和方法探索；旧划分的小优势不能证明新时期泛化。'),
('11月初，评估修正','时间划分、窗口审计；文章日期筛查；Q-Former掩码修复。','筛查C1为6,167／2,302／2,236事件；已审计跨划分共享价格bar为零。保留文章发布时间仍未认证。'),
('11月中，受控比较','R0–R3收益任务；同检查点正确／替换／移除文本；独立价格与Ridge参考。','不同任务、指标和样本不能混排。正确文字与替换文字近似，不等于所有文字模型无效。'),
('11月中后，扩展探索','方向损失、国债小样本池化／交叉注意力；Q-Former Stage3解冻smoke；官方Fed数据与时间对齐。','小样本国债与方向损失未提供优势；smoke仅证明参数会更新，不能当作预测改善。LoRA工具或提案不能写成已验证收益。'),
('11月末，研究重设计','所有允许的价格窗口训练；4／8／12层检查后转向训练机制、日历、Qwen输入规则和段落信息。','不再把增加容量视为充分解释；区分优化、信息输入与跨期泛化。'),
('12月，完整设计与新检查','事件预测token、波动率尺度、语义残差；完整价格重拟合、附录补全、内容干预；冻结八日条件检查。','学习训练集不等于改善以后预测；新数据也未确认文字增量优势。')],[1.05,2.65,2.8])
source('从初始提交至PR139的历史与证据复核','report/final/meeting-brief/history-review.md')
p('贡献分工按仓库证据说明：Adaeze负责早期基线、R0–R3设计与多项紧凑对照；Zhaohan/Joye贡献融合变体、缓存与追踪；Ziyun/Jessica贡献Q-Former修复、解冻验证和官方Fed数据工作；Nicole负责多项数据／对照集成、个人GPU执行、后期重设计与证据交付。提交作者不等于独占全部思想贡献；正式报告由四人最终核对个人贡献表。')
page()
# 3. Inputs and architecture.
h('方法：同一个预测问题，文字到底增加了什么')
fig('01-research-design.png','图1建议用于方法部分。所有未来分钟数都相对决策时刻；历史版本和实时可得性仍是条件假设。高清PNG、SVG和PDF另附。')
p('例子：公告14:00发布，14:05作出预测。模型已看到截至14:05收盘的35根五分钟OHLC，预测决策后5至30分钟的六个累计收益。主要比较决策后20和30分钟；不是预测公告后最初五分钟的反应。OHLC指开、高、低、收价格。')
p('价格网络以线性输入层映射到128维、经过4个Transformer块。一个共享可学习未来token复制六次，利用不同时间位置区分六个终点，再用线性读出。文本模块让价格条件化的查询读取当前／此前同类公告的段落，并在固定价格与元信息参考上学习修正。较大的设计改变包括因果历史波动率尺度、保留段落顺序与年龄，以及限制区间宽度损失干扰中位数预测。')
table(['数据范围','数量／作用'],[('原始复现','单个S&P500指数历史，不是500只股票面板；旧任务预测35／70／140根未来bar。'),('严格Fed主线','171篇训练、149篇重复使用的开发文本；全价格重拟合205,201个允许窗口。'),('最新段落方案','170篇可用训练文本；142篇开发文本、119个独立日期。'),('新时期条件检查','8个2026年公告、8个独立日期；不再拟合或挑选检查点。')],[1.4,5.1])
source('最新架构、输入输出、优化与冻结协议','experiments/volatility-semantic-innovation-v1/README.md')
page()
# 4. Final display graphics.
h('展示图：训练机制与跨期证据')
fig('02-fit-and-transfer.png','图2：同一文本训练路径的两个实测端点。训练误差下降，而较晚选择集误差上升；选中零修正。不能据此断言唯一失败原因。')
fig('03-frozen-evidence.png','图3：点和区间分别属于注明的样本与比较；全部跨零。新时期只有八日，无价格文本加元信息Ridge参考的正点估计值得后续研究，但尚未确认。不同期间未做差异显著性检验。')
page()
# 5. Results in readable native type.
h('关键数字：分别回答不同问题')
table(['比较与样本','结果','可以说什么'],[
('C1 R3，同2,236事件；4个OHLC通道、140步平均','正确文章80.615；替换文章80.618；零收益80.487 bp','这一个检查点未显示可靠文章收益。不能与Fed20／30分钟分数直接排名。'),
('旧Fed开发，142篇／119日','局部价格18.118；Persistence18.525 bp；点改善2.20%','5／10日期区块区间均跨零，且开发集反复使用。'),
('新八日，固定局部价格','9.421733 vs Persistence9.235015 bp；差−0.186718 bp','旧开发的正点估计未复现；所有留一日期平均差仍为负。'),
('新八日，独立无价格参考','文本+元信息9.101306 vs 元信息9.674087 bp；差+0.572782 bp','相对元信息点改善5.92%；5日区间[−0.305006,+1.450569]仍跨零。不是纯文本，也不是主融合模型。')],[1.5,2.6,2.4])
source('R3结果及配对不确定性','results/adaeze-screened-r3-h200-v2/summary.md');source('波动率与语义设计完整结果','results/volatility-semantic-innovation-v1/summary.md');source('八日冻结前向结果、来源与独立复算','results/fed-spx-conditional-forward-2026-v1/summary.md')
p('MAE是平均绝对误差，越小越好。此处收益以基点bp表示，1 bp等于0.01%；Persistence在收益空间中预测零变化。误差下降不是交易利润。主要问题是文字在同样本上是否超过价格和已知公告信息，不能只比较两个复杂模型。')
p('最新融合方案的文本与元信息修正均被此前选择阶段拒绝，选中零修正。因此Text、Metadata与LocalPrice完全相同；这个恒等关系不代表我们精确测得“文本信息为零”。无价格参考则是另一个已冻结的Ridge，必须分开解释。新八日的GlobalPrice误差更低，但不能看完这八日后把它改称事先选定的赢家。')
h('失败分析与有意思的线索')
bullet('可学习性已被检查：小样本、合成信号、输入敏感性与长训练都运行过；当前失败不能简单归咎于只有约90次更新。仍不能证明已找到全局最优训练配方。')
bullet('来源缺失是真问题：20篇季度纪要的SEP附录曾被遗漏；补全后仍选零修正，说明这个修复没有产生被验证的预测提升。段落以外的列表和表格提取也做了针对性修复。')
bullet('文字参考的新点估计在前后半段与所有留一平均中为正，是线索而不是确认；只有八个日期、历史文本字节与行情可得性未认证，严格门槛未通过。')
page()
# 6. Timing, scope and discussion.
h('五分钟视频：建议4:45，留15秒余量')
table(['时间','内容','画面与目的'],[
('0:00–0:25','项目标题、Team23、四人姓名；直观问题','开场标题页必须出现完整身份；用公告+价格例子。'),
('0:25–1:00','GS-Fuse复现与融合探索','解释门控像“决定听多少文字”；一句话交代MoE/Q-Former。'),
('1:00–1:35','为什么修正评估','90.7%属于我们旧划分；说明时间划分与仍有的时点限制。'),
('1:35–2:20','正确文字真的有用吗','同样本R3三数比较；解释Persistence与配对控制。'),
('2:20–3:40','更有针对性的设计','图1；205k价格窗口与171事件的区别；训练／迁移诊断可用图2。'),
('3:40–4:25','结果与局限','图3只讲关键点与区间；新八日是条件检查。'),
('4:25–4:45','结论与下一步','可靠评估、受控负面发现；更多独立事件与可追溯时点。')],[1.1,2.4,3.0])
p('时长是建议而非课程规定分配。英语稿约530词，应实际朗读计时，不能凭词数保证。若超时，先删除团队工作细节、专有ID和次要数字；保留任务、数据量、方法、主对照、结果和至少一个局限。')
h('截图视频要求逐项落实')
p('使用屏幕录制；首屏包含标题／队名／姓名。总时长不超过5:00，超过5:00的部分不计，超过5:10将被拒。覆盖问题与动机、相关工作位置、工作类型、数据及例子／预处理、输入输出与结构、重要设计、指标和基线、超出单次运行的证据、有效／无效及局限、结论和下一步。顺序和时间建议可调整。')
p('组会最值得决定：①主讲“可靠评估与文字增量检验”这条主线；②从三张展示图选两张进入主讲，另一张作为制作素材；③分配讲者并排练，核对贡献与名称。33项细节和大多数诊断留在报告或附录。')
page()
# 7–8. Script split in two meaningful blocks.
script=(HERE/'narration.md').read_text();body=script.split('## Narration\n\n',1)[1].split('\n## Source crosswalk',1)[0].strip();paras=[x for x in body.split('\n\n') if x.strip()]
h('英语口述稿：前半段')
p('屏幕首帧显示原项目完整标题、Team23及四人姓名。人名和个别数字可按组员实际发音调整；内容与数据比较范围不能省略。')
for x in paras[:4]:p(x)
page();h('英语口述稿：后半段')
for x in paras[4:]:p(x)
p('录制建议：在讲到旧划分缺陷后短暂停顿；结果只强调同条件比较与区间跨零。语气明确，避免不停道歉，也不使用“证明所有文字无用”“打败市场”等结论。')
page()
# 9–10. Original task ledger, readable plain language.
rows=[('A01','读真实网络、数据加载、损失与曲线'),('A02','复算预测幅度、相关与误差'),('A03','核查交易日历、bar与标签时点'),('A04','零值／中位数／日历基线及分组残差'),('A05','独立事件、时间覆盖与历史暴露审计'),('A06','固定假设、指标、开发和停止规则'),('B01','小样本与合成信号拟合'),('B02','输入、隐层、梯度与预测token敏感性'),('B03','匹配比较最后完成bar与embargo输入'),('B04','有限batch／学习率配方对照'),('B05','损失目标与梯度影响检查'),('B06','延长训练、降学习率与拟合差距'),('C01','全价格窗口Ridge／GBDT／Transformer'),('C02','可得特征和多尺度历史'),('C03','时间向前且边界purge的开发验证'),('C04','固定预训练价格参考'),('C05','分开检验收益与风险信息'),('D01','320篇文本的来源、版本与内容审计'),('D02','完整段落与2048前缀比较'),('D03','词法、类别、数字与政策探针'),('D04','仅使用过去同类公告构造变化'),('D05','同事件文本／元信息／价格参考'),('D06','分开初始反应与随后预测目标'),('E01','共同MLP与小交叉注意力比较'),('E02','六个价格条件查询读取公告段落'),('E03','冻结价格与顶层适配比较'),('E04','移除、过去替换及单模态参考'),('E05','删除段落及受控数字／方向联合编辑'),('F01','严格独立确认数据与候选冻结'),('F02','一次合格前向确认及不确定性'),('F03','满足真实成交条件后交易验证'),('F04','假设、失败图谱、结果表与叙述'),('F05','可复现记录、证据与交付')]
h('33项验收摘要：A至C')
p('“完成”指相应有限实验或审计已执行，不表示模型成功，也不表示所有未知问题已解决。逐项证据和原始验收措辞见原计划。')
table(['ID','有限任务','状态'],[(i,t,'已完成限定验收') for i,t in rows[:17]],[.65,4.3,1.55]);source('原计划与全部链接','docs/NEXT_PHASE_PLAN.md')
page();h('33项验收摘要：D至F')
table(['ID','有限任务','状态'],[(i,t,'部分完成' if i in ('F01','F02') else '条件不适用' if i=='F03' else '已完成限定验收') for i,t in rows[17:]],[.65,4.3,1.55])
p('D01仍有八个段落边界未知和一处图示无法完整判定，且历史可得性未全面认证；完成的是把这些问题查明并记录。E05的两个政策编辑案例有限且相关，不能把敏感性当作正确理解或准确预测。F01／F02仍需要合格的来源和足够独立日期；八日条件检查没有清除这些门槛。F03不强行执行或编造利润。')
page()
# 11+. Rubric evidence map, no claim this memo is final paper.
h('期末报告要求：与五分钟演讲分开安排')
p('用户截图规定Final Report为8–10页，并要求使用课程指定模板。模板链接在截图中被截断，不在此猜造完整地址；正式排版时使用课程原链接。这份会议材料本身不受正式报告页数分配约束。')
table(['要求','报告应放什么／现有证据'],[
('问题、动机、目标','保留中期“何时听文字”的问题，明确收益MAE与文本增量目标；区分定量目标和可解释性问题。'),
('相关工作与背景','按事件金融预测、时间序列基础模型、文本表示／融合组织；引用GS-Fuse、CAMEF、MOMENT及所用表示模型，并说明与我们问题的关系。'),
('模型与数据','旧复现与新Fed设计分开画；输入／输出形状、参数数量、数据来源、筛查、批采样与划分全部具体。'),
('指标、损失、优化','写清累计log收益、单位、事件权重和基线；给损失公式、优化器、batch、预算及训练选择规则。Ridge与神经网目标不同要说明。'),
('复现与实验深度','保留自己的基线图／日志／指标；实验家族按假设归类，不把排队、工具或smoke当完整准确率实验。'),
('结果、失败、消融','训练／验证分开；至少一个错误模式与一个设计对照。推荐训练迁移差距、文本替换、附录补全及零修正选择。'),
('讨论与结论','区分证据与可能解释；说明重复开发、N小、历史版本与行情可得性；不把置信区间跨零解释为等价。'),
('未来工作','从结果出发：更多独立且时点可追溯事件，扩展可验证来源；冻结比较后再确认。避免再无限加深网络。'),
('行政与披露','规范参考文献、成员贡献表、AI全流程贡献与核验方法、重要AI错误及修正实例、GitHub链接。'),
('可选加分','清楚的表示／特征图和额外受控实验可以支持展示；实验数量与漂亮图不能代替证据。')],[1.4,5.1])
page();h('可直接用于报告的方法核对')
counts=json.loads((HERE/'model-counts.json').read_text())
p(f"最新价格模块参数{counts['Price']:,}；元信息残差{counts['Metadata']:,}；文本残差{counts['TextResidual']:,}。这些是独立构造器逐参数计数，不含冻结Qwen权重或非参数校准缓冲。价格输入[B,4,35]，元信息[B,15]，输出中位数[B,6]、分位数[B,6,3]；文本段落1024维投影至128维。")
p('主要标签：y(i,h)=10000×log(C(i,t+h)/C(i,t))，t为决策时刻，h为分钟。主要MAE对h=20、30等权；同一发布时刻多文档总权重为1。若用权重w(i)，MAE=Σi w(i)(|误差20|+|误差30|)/(2Σi w(i))。不得将多文档或重叠窗口当独立事件数。')
p('最新神经配方：价格训练60轮、batch2048、AdamW学习率3×10⁻⁴；事件原生训练200轮、batch32、800次更新、学习率10⁻³；权重衰减0.01、梯度裁剪1，均按已固定的选择规则。损失为六终点MAE加0.25倍外侧分位数pinball项，再除一个训练期固定尺度；分位宽度梯度与中位数表征分离。全训练重拟合严格沿用选中预算，不能把每条路径都写成完整200轮。详细暖启动／余弦计划以协议和执行记录为准。')
source('模型接口、完整损失和训练规则','experiments/volatility-semantic-innovation-v1/README.md')
page()
h('AI披露、常见质询与提交前核对')
p('建议如实披露：AI参与代码检查、实验实现和执行、数据来源整理、结果复算、图表与写作草案。核验包括冻结输入与源代码哈希、目标访问门禁、基线和配对控制、单独重算指标及云端读回。多代理复核仍属于AI辅助核验，不等于已经完成独立人工同行评审。四名组员应理解并最终确认报告与录制内容。')
p('有意义的纠错实例：发现旧Qwen缓存未遵循所固定tokenizer的默认终止标记，建立版本化重编码与匹配比较；修正时间戳单位换算后，在打开新目标前通过时钟门禁；发现仅抽取HTML段落会漏掉列表／表格，增加保留结构的抽取器并限定其验收范围。纠错支持流程可靠性，不自动证明预测提升。')
table(['可能被问到','简明回答'],[
('是不是证明文本没用？','没有。结果只约束已测试的输入、模型和时间范围；小样本及可得性限制仍在。'),
('为什么不继续加大模型？','容量和训练路径已做有限检查；训练拟合好而较晚选择差，使数据与迁移问题更值得优先检查，但没有证明唯一原因。'),
('为什么171事件但205k窗口？','前者是配对公告文本，后者是单个指数所有允许价格窗口；更多重叠价格窗不会制造独立文本事件。'),
('2.20%是不是成功？','是重复开发的点估计，区间跨零，且新八日未复现，不能宣传稳定优势。'),
('八日文字正改善是不是突破？','是另一个无价格参考的次要对照，含元信息；区间跨零且来源条件未清，值得后续验证。'),
('门控／注意力图能证明原因吗？','只能说明模型行为；需要匹配对照和额外假设才能归因。'),
('任务做完是否等于研究成功？','不等于。30项有限验收完成，严格独立确认两项未清；演讲必须承认这个差别。')],[2,4.5])
p('录制前由团队实际完成：核对四人姓名与贡献；实际朗读计时；确认图表字号与单位；录完检查声画和5:00限制；使用课程规定位置提交。不得把本稿或现有旧PPT直接视为已提交视频。')
q=p('主要外部方法来源：');link(q,'GS-Fuse原论文','https://arxiv.org/html/2605.28520v1',True);q.add_run('。仓库中的90.7%重叠结论属于我们旧划分；不是对原作者所有实验的判定。')
source('项目GitHub与可复现证据','README.md')
# Review log is appended only after the review is actually carried out.
review=HERE/'review-log.md'
if review.exists():
 page();h('多轮审查与修改记录')
 for line in review.read_text().splitlines():
  if line.startswith('#'):continue
  if line.strip():p(line.lstrip('- '))
d.save(HERE/'gs-fuse-presentation-discussion.docx')
print(HERE/'gs-fuse-presentation-discussion.docx')
