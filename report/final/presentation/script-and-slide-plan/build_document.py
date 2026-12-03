"""Standalone recording script and exact slide-production handoff; original Docs untouched."""
from pathlib import Path
import sys,json,re
HERE=Path(__file__).parent.resolve()
ROOT=HERE.parents[3]
sys.path.insert(0,str(ROOT/'report/final/meeting-brief'))
from brief_layout import *
from brief_additions import PROJECT_LINKS
HERE=Path(__file__).parent.resolve()
DATA=json.loads((HERE/'content.json').read_text())
SL=DATA['slides']
language('en')
d.core_properties.title='GS-Fuse Recording Script and Slide Plan'
d.core_properties.subject='Plain-language English script and exact eight-slide production handoff'
GITHUB='https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/'
JOYE='f6760f6e3954743627580eaece3643ab81dd2b13'
PACK=GITHUB+'tree/main/report/final/presentation/script-and-slide-plan'
ASSET=GITHUB+'raw/refs/heads/main/report/final/presentation/script-and-slide-plan/assets/'
def ev(label,path,joye=False):
 q=p();q.paragraph_format.line_spacing=Pt(12);q.paragraph_format.space_after=Pt(3)
 r=q.add_run('Source (not spoken): ');r.italic=True;r.font.size=Pt(9)
 link(q,label,GITHUB+'blob/'+(JOYE if joye else 'main')+'/'+path,True)
 for r in q.runs:r.font.size=Pt(9)
 return q
def exact(n):
 table(['Exact text to put on the slide'],[('\n'.join(SL[n-1]['onscreen']),)],[6.5])
def note(label,text):
 q=p();q.add_run(label+' ').bold=True;q.add_run(text)
def picture(name,caption,width=6.2):
 d.add_picture(str(HERE/'assets'/name),width=Inches(width));q=d.paragraphs[-1];q.alignment=1;q.paragraph_format.line_spacing=1.;q.paragraph_format.keep_with_next=True
 p(caption,'Caption Note')
def stamp(n):
 before=sum(s['words'] for s in SL[:n-1]);end=before+SL[n-1]['words'];total=DATA['words']
 def mm(v):return f'{v//60}:{v%60:02d}'
 return f'{mm(round(before*310/total))}–{mm(round(end*310/total))}'
def slidehead(n):sub(f"Slide {n} — {SL[n-1]['title']}")

p('GS-Fuse Recording Plan','Title')
p('Complete English script and exact eight-slide instructions','Subtitle')
p('Learning When to Listen: Event-Aware Text Fusion for Financial Forecasting\nTeam 23\nYuening Lyu (Nicole), Adaeze Ilodianya (Adaeze)\nZiyun Chen (Jessica), Zhaohan Liu (Joye)\nWorking copy, December 2, 2026')
h('Use this copy to build the presentation')
p('This version integrates the earlier team work, the later Fed investigation and Joye/Zhaohan’s new daily-market experiment. It is a focused production guide; the longer meeting document remains background reading. The original shared Google Doc is unchanged.')
note('Read aloud:', 'Only the paragraphs in Part A. All timing, slide instructions, source labels and notes are preparation material.')
note('Rehearsal target:', f"{DATA['words']} words, about 5:10 at {DATA['words']/310*60:.0f} words per minute, before extra pauses. This is a working-length draft, not a verified recording duration.")
note('Course limit:', 'The submitted video must be no longer than 5:00. Content after 5:00 is ignored; recordings over 5:10 are rejected. Use the suggested cuts and time the actual recording. Due Friday, December 4, 2026, 6:00 p.m. Eastern.')
table(['Slide','Estimated rehearsal time','Purpose'],[(str(s['n']),stamp(s['n']),s['title']) for s in SL],[.55,1.45,4.5])
p('Part A is the complete script. Part B gives exact slide text, visuals and source values. Part C is a copy-ready request for the new slide-making chat, plus links and scientific guardrails.')

page();part('A  COMPLETE TALKING SCRIPT');h('Slides 1–4 — question, starting work and fair evaluation')
for s in SL[:4]:
 sub(f"Slide {s['n']}  ({stamp(s['n'])})")
 p(s['script'])
ev('Original project history and ownership','report/final/meeting-brief/history-review.md')
ev('Same-checkpoint article comparison','results/adaeze-screened-r3-h200-v2/summary.md')
ev('Fed inputs, forecast times and training coverage','experiments/volatility-semantic-innovation-v1/README.md')
page();h('Slides 5–8 — designs, results and conclusion')
for s in SL[4:]:
 sub(f"Slide {s['n']}  ({stamp(s['n'])})")
 p(s['script'])
ev('Latest restored-text training and later selection','results/fed-sep-text-restoration-v1/summary.md')
ev('Frozen eight-date conditional check','results/fed-spx-conditional-forward-2026-v1/summary.md')
ev('Joye/Zhaohan’s masked-text daily results','results/camef-direction-ft-confirm-v1/summary.md',True)

page();part('B  EXACT SLIDE CONTENT AND VISUALS');h('Slides 1–2 — establish the question and team foundation')
p('Each heading gives the slide title. Each text block lists the required visible wording; put it in the diagram, labels or callouts as appropriate. Do not repeat the same wording as extra bullets beside an existing figure.')
slidehead(1);exact(1)
note('Visual and placement:', 'Use a clean title slide. Place the full project title in the upper half, Team 23 and the four names below it, in the exact order shown. Put the question as one short line at the bottom. A small announcement icon and simple price-line illustration are optional; label any illustration as conceptual, not real observations.')
note('Speaker notes:', 'Use the Slide 1 paragraph in Part A. Do not read the full name list aloud. The full title and all four names must be visible at the beginning of the video.')
slidehead(2);exact(2)
note('Visual and placement:', 'Draw two inputs, “Recent prices” and “Announcement text,” entering a central “How much should we use the words?” switch and then one “Forecast” box. Beneath it, show two small extension cards: “Choose specialists” and “Read selected text.” Use one sentence per card; no result numbers on this slide.')
note('Technical names for the slide maker:', 'The starting system is GS-Fuse. The two extensions are MoE and Q-Former. These names can appear in small parentheses after the plain labels; they are not additional words to read aloud. Keep earlier team credit; do not present these as inventions of the 33-task program.')
note('Speaker notes:', 'Use the Slide 2 paragraph in Part A. Its final sentence is an optional cut.')
ev('Team history and GS-Fuse source reference','report/final/meeting-brief/history-review.md')

page();h('Slides 3–4 — show why the comparison changed and define the task')
slidehead(3);exact(3)
note('Visual and placement:', 'Use a before/after diagram, not a dense table. Left: “Our old split,” with one highlighted price-window strip duplicated in training and test, and a 90.7% callout. Right: “Date-based split,” with separated training, selection and test strips. Below: “Correct article ↔ substituted article: little change.” The duplicated strip is a schematic, not a plotted price series.')
note('Evidence detail for notes only:', 'The screened C1 split has 6,167 training, 2,302 validation and 2,236 test events, with zero audited shared cross-split price bars. At the tested R3 checkpoint, return errors were 80.615 bp with correct articles, 80.618 with substituted articles and 80.487 for zero return. Those are averages over four OHLC channels and 140 future steps. Keep the three scores in notes; they are a different task from the Fed scores.')
ev('R3 paired article comparison','results/adaeze-screened-r3-h200-v2/summary.md')
slidehead(4);exact(4)
note('Visual and placement:', 'Use a horizontal time line. Mark 2:00 “Statement released,” 2:05 “Decision; first reaction already observed,” and six forecast points at 2:10, 2:15, 2:20, 2:25, 2:30 and 2:35. Highlight 2:25 and 2:35 as the scored endpoints. Show a small observed-history strip to the left; do not give it invented price values.')
note('Two small data callouts:', '“205,201 allowed price-training windows” and “170 usable paragraph documents, from 171 candidate training documents.” Add the short footer “One index, not 500 stocks; overlapping training windows are not independent announcements.”')
note('Clock assumption:', 'Completed bars are assumed available at their close. Forecast horizons are measured after the 2:05 decision, not after 2:00. Do not imply the initial five-minute reaction is being predicted.')
ev('Data and decision-clock protocol','experiments/volatility-semantic-innovation-v1/README.md')

page();h('Slide 5 — one understandable method diagram')
exact(5)
picture('01-price-and-text-method.png','Use asset 01-price-and-text-method. Its labels can be rebuilt as native slide boxes and arrows. This is a simplified diagram, not an exact computational graph.')
note('Visual and placement:', 'Use the method diagram as the main content. Keep the two input paths and the connection from prices into the text reader. The six output times must be legible. Do not add technical blocks that the narration never explains.')
note('Technical details for notes only:', 'Fed price backbone: width 128, four Transformer blocks; one learned future token copied six times with different time positions, and linear input/readout. Full paragraph vectors from Qwen3 Embedding feed the reader; earlier text is conditional on eligibility. The readout proposes a correction to the price/event-information reference. The past-price scale accounts for changing volatility.')
note('Small optional footer:', '“33-task investigation: dates, learning, text content and later-date checks.” If the task status is discussed, it is 30 bounded completions, two partial strict-confirmation tasks and one conditional non-applicability—not 33/33.')
ev('Architecture and frozen comparisons','experiments/volatility-semantic-innovation-v1/README.md')

page();h('Slide 6 — separate learning from forecasting')
exact(6)
picture('02-fed-training-and-later-errors.png','Use asset 02-fed-training-and-later-errors: the measured restored-text training trajectory.',width=6.0)
note('Visual and placement:', 'Give the curve most of the slide. Keep two distinct labels: “Training examples” and “Later selection examples.” Place “Selected text adjustment: zero” as a short takeaway beside or below it. The small eight-date result is a separate text callout, not another point on the training plot.')
note('Exact graph values:', 'Use all 21 points in figure-data.json: 0–200 training passes, 20/30-minute mean absolute error in basis points. Training: 27.129 → 2.320; later selection: 13.652 → 15.241. Documents: 114 training / 56 selection. One basis point = 0.01 percentage point.')
note('Separate eight-date callout:', '“Eight new dates: price forecast 9.42 bp vs no change 9.24 bp; lower is better.” Separate sample, conditional 20/30-minute check; not strict confirmation or a continuation of the training curve.')
note('Metric correction:', 'The old meeting graphic mislabeled this error as a six-horizon mean. Use this corrected 20/30-minute graphic.')
ev('Restored-text curve and exact values','results/fed-sep-text-restoration-v1/metrics.json')
ev('Eight-date score','results/fed-spx-conditional-forward-2026-v1/summary.md')

page();h('Slide 7 — give Joye’s result its own setting and measure')
exact(7)
picture('03-daily-text-masked-result.png','Use asset 03-daily-text-masked-result. The two rows use the same daily task and no-text reference; the whiskers retain the reported uncertainty.')
note('Visual and placement:', 'Show two horizontal points with uncertainty bars and a vertical zero line. Teal: real text pairings with dates/numbers hidden, +2.49%. Gray: scrambled training pairings, +0.04%. Positive means lower squared prediction error. Put “Promising; needs independent confirmation” directly below the graph.')
note('Exact supporting context:', 'CAMEF contains AI-written event summaries, with 5,223 training events reported in this study. The main score averages four standardized daily targets: changes in two-year and ten-year Treasury yields, log VIX, and the market return. Next-session scoring has 810 trading sessions; same-session scoring has 811 and is not the headline here.')
note('Short slide footer:', '“AI-written summaries grouped by day; availability at the time unverified; reused validation. Different task and measure from Fed.” In fine print retain: “Real arm chosen using earlier examples; scrambled comparator uses a fixed training duration.” The supplied figure includes this distinction.')
ev('Masked-text result and control design, pinned teammate commit','results/camef-direction-ft-confirm-v1/summary.md',True)

page();h('Slide 8 — the conclusion and a practical cut list')
exact(8)
note('Visual and placement:', 'Use two equal columns: “Minute-level Fed study” with “No dependable text benefit established,” and “Daily summary study” with “Promising result, not independently confirmed.” One shared line at the bottom: “Next: new dates and text verified as available at the time.” Do not use a winner’s trophy, profit graphic or universal “text works/text fails” headline.')
note('Speaker notes:', 'Use the Slide 8 paragraph in Part A. The presentation is about the research question and evidence, not a list of 33 activities. Retain the team’s reproduction, extensions and evaluation contribution.')
sub('Cuts for a submission under five minutes')
cuts=[
 ('First cut: Slide 2','This gave us a working starting point, but a small improvement alone could not tell us whether the correct words actually mattered.'),
 ('Second cut: Slide 5','Across a thirty-three-task plan, we checked the dates, training, missing text, and whether changing the words changed the forecast.')
]
table(['Cut','Delete this exact sentence','Words'],[(a,b,str(len(re.findall(r"\b[\w]+(?:[’'-][\w]+)*\b",b)))) for a,b in cuts],[1.25,4.65,.6])
removed=sum(len(re.findall(r"\b[\w]+(?:[’'-][\w]+)*\b",b)) for _,b in cuts)
p(f"Together these remove {removed} words, about {removed/(DATA['words']/310):.0f} seconds at the draft pace, leaving roughly {DATA['words']-removed} words. Use the saved time for pauses and transitions. Actual recorded duration determines whether it meets the five-minute rule.")
note('Keep even when cutting:', 'The first five-minute reaction is already observed; the two tasks have different targets and measures; Joye’s positive result remains preliminary. Do not cut all limitations while keeping the improvement number.')

page();part('C  HANDOFF TO THE SLIDE-MAKING CHAT');h('Copy this request into the new chat')
prompt='''Create an editable eight-slide English presentation from the attached GS-Fuse Recording Script and Slide Plan. Follow the exact slide order and the “Exact text” blocks in Part B. Put the corresponding Part A paragraph in each slide’s speaker notes. Use the supplied three figures or rebuild them faithfully from the stated data. The audience is undergraduate students who have never seen the project. Use the plain labels in this guide, with no unexplained jargon or extra claims.

Use a polished 16:9 design: white background, navy headings, teal highlights, restrained amber for the later-selection curve, generous spacing, large type and short lines. Keep the four names in the specified order, with Yuening Lyu (Nicole) first. All four names and the full project title must appear on Slide 1.

Make simple native diagrams for Slides 2–4; do not invent price observations or announcement quotations. Slides 5–7 have embedded reference figures plus downloadable assets. Keep the task names, units, sample sizes and limitations with the figures. Do not combine the minute-level Fed errors and the daily-market percentage gain on one numerical axis. The daily +2.49% is squared-error reduction, not trading profit or direction accuracy.

The full script is a rehearsal draft targeted at about 5:10. Apply the suggested cuts for a submitted recording under five minutes. Keep a shorter version in notes if useful. Do not add slides to explain every task, create extra results, or change the original shared Google Doc.'''
p(prompt)
sub('Assets ready for download or extraction')
for name,desc in [('01-price-and-text-method','Slide 5 method diagram'),('02-fed-training-and-later-errors','Slide 6 complete measured curve'),('03-daily-text-masked-result','Slide 7 daily result and control')]:
 q=p();link(q,desc+' — PNG',ASSET+name+'.png',True);q.add_run('; ');link(q,'SVG',ASSET+name+'.svg',True);q.add_run('; ');link(q,'PDF',ASSET+name+'.pdf',True)
p('The PNGs are also embedded in this DOCX. If the new chat cannot fetch links, it can extract those images from the Word file. Exact plot values and derivations are in figure-data.json, with native source metrics linked on the next page.')
external('Versioned source pack and machine-readable chart data',PACK)

page();h('Evidence, links and limits for the slide maker')
note('Source scope:', 'Nicole’s materials use GitHub main. Joye/Zhaohan’s new results are cited at commit f6760f6; that branch had not been merged into main when reviewed. Aggregate values and relevant code were inspected; private per-event predictions were not independently rerun for this presentation document.')
ev('Whole-team history and attribution','report/final/meeting-brief/history-review.md')
ev('R3 correct versus substituted articles','results/adaeze-screened-r3-h200-v2/summary.md')
ev('Fed model protocol and all-price training','experiments/volatility-semantic-innovation-v1/README.md')
ev('Restored-text result and complete recorded curve','results/fed-sep-text-restoration-v1/metrics.json')
ev('Frozen conditional eight-date check','results/fed-spx-conditional-forward-2026-v1/summary.md')
ev('Joye/Zhaohan’s full new study','results/text-forecasting-report-v1/report.md',True)
ev('Masked-text follow-up rules and limitations','docs/experiments/DIRECTION_FT_CONFIRM_PREREG.md',True)
sub('Chart units that must stay correct')
p('The Fed training figure uses mae_20_30_bp. The daily figure uses mean squared-error reduction across four standardized targets. For readable percentage whiskers, divide each reported absolute-gain interval by the observed baseline MSE (0.9382677222512988) and multiply by 100: real +2.4875%, interval [1.6487%, 3.4719%]; scrambled +0.0405%, interval [−0.1447%, 0.2714%]. These are scaled reported 97.5% intervals on reused validation, not a fresh confirmation or a causal decomposition.')
p('The real daily arm uses a training-period selection rule; the scrambled comparator is scored at a fixed step. Do not describe it as the same saved checkpoint or a perfectly identical selection procedure. Masking dates and numbers leaves topic words and possible timing information. The same-session task also lacks a verified within-day information cutoff; the headline here is next-session performance.')
sub('Useful project destinations')
for en,cn,url,ne,nz in PROJECT_LINKS:
 if en in ['GitHub — canonical project record','Research Home — readable overview','W&B — research project','03 Presentation']:
  external(en,url)
p('Storage: this document and small figure sources are the handoff. No additional raw market data, model weights, text caches or temporary page renders are needed for slide production. The original shared Google Doc remains a separate version; this is a new copy.')
d.save(HERE/'gs-fuse-recording-script-and-slide-plan.docx')
print(HERE/'gs-fuse-recording-script-and-slide-plan.docx')
