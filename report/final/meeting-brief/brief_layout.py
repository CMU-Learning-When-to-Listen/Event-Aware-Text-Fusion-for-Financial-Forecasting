"""Shared native Word layout for the Chinese and English meeting briefs."""
from pathlib import Path
import json,re
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).parent
BASE='https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/main/'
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
for name,size in [('Title',24),('Heading 1',17),('Heading 2',13)]:
 d.styles[name].font.size=Pt(size);d.styles[name].font.bold=True;d.styles[name].paragraph_format.keep_with_next=True;d.styles[name].paragraph_format.line_spacing=Pt(size+5)
for b in d.styles['Title'].element.xpath('./w:pPr/w:pBdr/w:bottom'):b.set(qn('w:val'),'nil')
d.styles['Heading 1'].paragraph_format.space_before=Pt(10)
for nm in ('Title','Heading 1'):d.styles[nm].font.color.rgb=RGBColor.from_string('153650')
d.styles['Heading 2'].font.color.rgb=RGBColor.from_string('176B73')
from docx.enum.style import WD_STYLE_TYPE
st=d.styles.add_style('Part Label',WD_STYLE_TYPE.PARAGRAPH);st.base_style=d.styles['Normal'];st.font.size=Pt(10);st.font.bold=True;st.font.color.rgb=RGBColor.from_string('176B73');st.paragraph_format.keep_with_next=True;st.paragraph_format.space_before=Pt(3);st.paragraph_format.space_after=Pt(4)
st=d.styles.add_style('Caption Note',WD_STYLE_TYPE.PARAGRAPH);st.base_style=d.styles['Normal'];st.font.size=Pt(10);st.paragraph_format.line_spacing=Pt(13)
current_part='';part_changed=False
def part(text):
 global current_part,part_changed
 current_part=text;part_changed=True

d.core_properties.title='GS-Fuse presentation discussion brief';d.core_properties.subject='Five-minute video plan and evidence for the final report';d.core_properties.author='Yuening Lyu (Nicole), Adaeze Ilodianya (Adaeze), Ziyun Chen (Jessica), Zhaohan Liu (Joye)';d.core_properties.keywords='GS-Fuse, reproducibility, presentation, evidence'
def p(text='',style=None):return d.add_paragraph(text,style)
pending_break=False
def h(text):
 global pending_break,part_changed
 if part_changed:
  label=p(current_part,'Part Label')
  if pending_break:label.paragraph_format.page_break_before=True;pending_break=False
  part_changed=False
 q=d.add_heading(text,1)
 if pending_break:q.paragraph_format.page_break_before=True;pending_break=False
 return q
def link(par,label,path,absolute=False):
 rel=par.part.relate_to(path if absolute else BASE+path,RT.HYPERLINK,is_external=True);e=OxmlElement('w:hyperlink');e.set(qn('r:id'),rel);r=OxmlElement('w:r');pr=OxmlElement('w:rPr');c=OxmlElement('w:color');c.set(qn('w:val'),'175A91');pr.append(c);u=OxmlElement('w:u');u.set(qn('w:val'),'single');pr.append(u);r.append(pr);t=OxmlElement('w:t');t.text=label;r.append(t);e.append(r);par._p.append(e)
SOURCE_LABEL='证据：'
def language(code):
 global SOURCE_LABEL
 SOURCE_LABEL='Evidence: ' if code=='en' else '证据：'
def source(label,path):
 q=p();q.paragraph_format.space_after=Pt(4);q.add_run(SOURCE_LABEL).italic=True;link(q,label,path)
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
    sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'153650');pr.append(sh)
   for q in c.paragraphs:
    q.paragraph_format.space_after=Pt(4);q.paragraph_format.space_before=Pt(3)
    q.paragraph_format.line_spacing=Pt(14)
    for r in q.runs:
     r.font.size=Pt(11);r.bold=i==0
     if i==0:r.font.color.rgb=RGBColor(255,255,255)
   if i%2==0 and i>0:
    sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'F2F5F7');pr.append(sh)
  tr=row._tr.get_or_add_trPr();no=OxmlElement('w:cantSplit');tr.append(no)
  if i==0:rep=OxmlElement('w:tblHeader');tr.append(rep)
 return t
def fig(name,caption,width=6.5):
 d.add_picture(str(HERE/'figures'/name),width=Inches(width));ip=d.paragraphs[-1];ip.alignment=1;ip.paragraph_format.line_spacing=1.0;ip.paragraph_format.keep_with_next=True;q=p(caption,'Caption Note');q.paragraph_format.keep_with_next=False
 for r in q.runs:r.font.size=Pt(10)
def page():
 global pending_break
 pending_break=True
fp=sec.footer.paragraphs[0];fp.alignment=1;r=fp.add_run('Team 23  /  Discussion brief  /  ');r.font.size=Pt(10);field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');fp._p.append(field)

def sub(text):return d.add_heading(text,2)
def explain(term,text):
 q=p();q.add_run(term+' ').bold=True;q.add_run(text);return q
def external(label,url,note=''):
 q=p();link(q,label,url,True)
 if note:q.add_run(' — '+note)
 return q
