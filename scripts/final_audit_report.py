"""Concise six-page scientific audit, built with the bundled document runtime."""
from pathlib import Path
import csv,json,hashlib,io
from xml.sax.saxutils import escape
from PIL import Image
from pypdf import PdfReader,PdfWriter
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph,Table,TableStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT=Path(__file__).resolve().parents[1];FIG=ROOT/'figures'/'final_audit';LOG=ROOT/'logs'/'final_audit'
DEST=ROOT/'deliverables'/'final_scientific_audit';DEST.mkdir(parents=True,exist_ok=True)
WORK=ROOT/'work'/'final_scientific_audit_report';WORK.mkdir(parents=True,exist_ok=True)
for name,file in [('Arial','arial.ttf'),('Arial-Bold','arialbd.ttf'),('Arial-Italic','ariali.ttf')]:pdfmetrics.registerFont(TTFont(name,str(Path('C:/Windows/Fonts')/file)))
pdfmetrics.registerFontFamily('Arial',normal='Arial',bold='Arial-Bold',italic='Arial-Italic',boldItalic='Arial-Bold')
BODY=ParagraphStyle('Body',fontName='Arial',fontSize=9.7,leading=13.0,textColor=colors.black)
SMALL=ParagraphStyle('Small',parent=BODY,fontSize=8.5,leading=11.2)
CAPTION=ParagraphStyle('Caption',parent=BODY,fontSize=8.6,leading=11.4)
CELL=ParagraphStyle('Cell',parent=BODY,fontSize=8.0,leading=10.4)
W,H=A4;M=34;WIDTH=W-2*M
audit=json.loads((LOG/'audit_summary.json').read_text());checks=json.loads((LOG/'final_artifact_validation.json').read_text())
assert checks['status']=='passed'
def rows(name):
    with (FIG/name).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
examples=rows('example_neurons.csv');evaluation=rows('heldout_model_validation.csv')
baselines=rows('raw_vs_smoothed_baselines.csv');counts=rows('unit_mask_vs_paper_counts.csv')
rmse=rows('original_ED6b_curve_comparison.csv')
stream=io.BytesIO();c=canvas.Canvas(stream,pagesize=A4)
c.setTitle('Steinmetz 2019 final scientific reproduction audit');c.setAuthor('Hasti Ebrahimzadeh Navabi')
layout=[];page=0
def para(text,y,style=BODY,gap=7):
    p=Paragraph(text,style);_,h=p.wrap(WIDTH,H);bottom=y-h
    assert bottom>=39,('Text overflow',page,bottom,text[:90])
    p.drawOn(c,M,bottom);layout.append({'page':page,'type':'paragraph','bottom':round(bottom,2),'height':round(h,2)})
    return bottom-gap
def heading(text,y):
    c.setFont('Arial-Bold',11.3);c.drawString(M,y,text);return y-16
def header(title):
    global page
    page+=1
    c.setFont('Arial-Bold',16);c.drawString(M,H-30,'Steinmetz 2019 scientific reproduction audit')
    c.setFont('Arial',8.5);c.drawString(M,H-46,'Hasti Ebrahimzadeh Navabi | Biomedical Engineering | Amirkabir University of Technology')
    c.setFont('Arial',8);c.drawRightString(W-M,H-61,'08 December 2026')
    c.setFont('Arial',7.2);c.drawString(M,20,'Real-data audit | New identified examples | Full numerical identity is not established')
    c.drawRightString(W-M,20,f'{page} / 6')
    return heading(title,H-82)
def image(stem,y,max_h):
    p=FIG/f'{stem}.png';im=Image.open(p);w,h=im.size;s=min(WIDTH/w,max_h/h);fw,fh=w*s,h*s
    bottom=y-fh;assert bottom>=39
    c.drawImage(str(p),M+(WIDTH-fw)/2,bottom,width=fw,height=fh)
    layout.append({'page':page,'type':'figure','stem':stem,'bottom':round(bottom,2),'height':round(fh,2)})
    return bottom-8
def table(data,y,widths=None,height=None):
    values=[[Paragraph(escape(str(x)),CELL) for x in row] for row in data]
    t=Table(values,colWidths=widths or [WIDTH/len(data[0])]*len(data[0]),rowHeights=height)
    t.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'MIDDLE'),('BACKGROUND',(0,0),(-1,0),colors.HexColor('#eeeeee')),
        ('LINEBELOW',(0,0),(-1,0),.6,colors.HexColor('#888888')),('LINEBELOW',(0,1),(-1,-1),.3,colors.HexColor('#d9d9d9')),
        ('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4)]))
    _,h=t.wrap(WIDTH,H);bottom=y-h;assert bottom>=39,('Table overflow',page,bottom)
    t.drawOn(c,M,bottom);layout.append({'page':page,'type':'table','bottom':round(bottom,2),'height':round(h,2)})
    return bottom-9

y=header('1  Single-neuron responses and the Figure 2 comparison')
y=para('The computational audit was executed, including native reduced-rank regression and nested kernel tests. Seven of eight frozen Figure 4 examples pass the even-trial Choice criterion; one fails. These are documented reconstructions, not recovery of the original example cells.',y,SMALL)
y=image('figure_2abc',y,589)
y=para('Ticks are raw spikes and rows are trials. Black dots mark task movement relative to stimulus (top) or stimulus relative to movement (bottom); Passive has no invented choice markers. Correct requires unilateral stimulus, initial direction and positive feedback. SUB 594 is retained with only <b>5 Correct contra trials</b>; the 767 alternative is supplied separately. The comparative SUB decision is qualitative and is not an independent post-selection confirmation.',y,CAPTION)
c.showPage()

y=header('2  Choice-kernel testing and the Figure 4e comparison')
y=image('figure_4e',y,283)
y=para('Orange and blue are contralateral and ipsilateral initial choices relative to the recorded left hemisphere. Curves use even task IDs only; shading is +/-1 SEM across trials. All eight cells passed discovery full-model EV >=2% and nested Choice residual EV >2%. CP 1217 failed the evaluation threshold and is visibly marked; it was not replaced after evaluation.',y,CAPTION)
data=[['Area','Cluster','Original','Session','CV %','Test %','Evaluation']]
for r in [x for x in examples if x['panel']=='figure_4e']:
    e=next(x for x in evaluation if x['session']==r['session'] and x['cluster_id']==r['cluster_id'])
    data.append([r['region'],r['cluster_id'],r['original_id'],r['session'],f"{100*float(e['discovery_Choice_ev']):.2f}",f"{100*float(e['heldout_Choice_ev']):.2f}",'confirmed' if e['heldout_Choice_above_2pct']=='True' else 'NOT confirmed'])
y=table(data,y,[35,43,48,171,61,61,WIDTH-419])
y=heading('What the model establishes',y-1)
y=para('Six Vision kernels, shared Action and signed Choice were fitted. A new basis was learned after excluding each tested kernel group; its residuals were then predicted using that group alone, with trial CV. This goes beyond a difference in average firing rates. Forebrain bilateral motor contributions were assessed at movement onset, consistent with the paper\'s Figure 4f/g description. Kernel components and all neuron identities are supplied.',y)
y=para('The new model cohort uses discovery-only eligibility and bases; it is not the final published cohort. Legacy figures had previously been viewed, so computationally disjoint odd/even data should not be described as prospective blinding. The published 0.33% false-positive calibration is not claimed for this analysis.',y,SMALL)
c.showPage()

y=header('3  Task context and Passive presentation in Figure 5a')
y=image('figure_5a',y,300)
y=para('Task Miss trials (blue) and Passive presentation (grey) have matched non-zero contralateral stimulus contrasts. Contra describes stimulus side, not a restriction on choice direction. The same neurons are used across conditions; shading is neuron SEM, not an independent-animal confidence interval.',y,CAPTION)
y=heading('Behavior, inclusion and sampling',y-1)
y=para('Go pools left and right initial movements without requiring correct feedback. Released hasLeft, hasRight and hasNone flags are intersected with trials.included; a literal translation matches all 39 sessions. There are 9,538 initially included and 6,474 neural-window-eligible task trials. The 35 matched sessions contribute 960 trials per condition in the primary draw, sampled without replacement with equal contra-contrast counts.',y)
y=para('First-onset labels and final registered choice are distinct: 223 of 3,699 eligible Go trials differ. Fifteen of 2,775 author-defined NoGo trials have a physical movement-interval overlap. Passive is retained as a context; it is not a guarantee of physical immobility. These diagnostics are exposed in behavior_concordance.csv.',y,SMALL)
y=heading('Ipsilateral stimulus contrast is not balanced by contra-only matching',y-2)
y=table([['Condition','Primary trials','Ipsilateral contrast >0'],['Go','960','69.2%'],['Miss','960','57.2%'],['Passive','960','40.4%']],y,[100,160,WIDTH-260])
y=para('Joint matching of left and right contrast retains 27 sessions and 492 trials per condition. A primary-policy control on those same 27 sessions separates stimulus balance from cohort changes. Twenty-one seeds were evaluated. This is a sensitivity analysis, not a reason to reinterpret the original paper as having matched both sides.',y)
c.showPage()

y=header('4  Visual cortex and thalamus in Extended Data Figure 6b')
y=image('extended_data_6b',y,151)
y=para('Task Go includes both choice directions; Task Miss and Passive use the same fixed neurons. Ipsilateral contrast is not forced to zero in the primary comparison. Rates are trial averages within neuron, then equal-weight averages across neurons.',y,CAPTION)
y=image('source_ED6b_comparison',y,154)
y=para('Solid: audited reproduction; dashed: original figure traced from the supplementary JPEG. These references are approximate image estimates, with roughly 1-2 pixels of calibration/tracing uncertainty. Nearly flat LGd Passive has low shape correlation (0.31); it should not be described as an exact curve match.',y,SMALL)
data=[['Area','Approx. RMSE Go','Miss','Passive']]
for region in ['VISp','LGd','LP']:
    data.append([region]+[f"{float(next(r for r in rmse if r['region']==region and r['condition']==cond and r['policy']=='primary')['rmse_spikes_per_s']):.2f}" for cond in ['Go','Miss','Passive']])
y=table(data,y,[65,154,154,WIDTH-373])
y=heading('Raw counts compared with the literal author-filter estimates',y-2)
data=[['Area','Go raw / filtered','Miss raw / filtered','Passive raw / filtered']]
for region in ['VISp','LGd','LP']:
    rr=[next(r for r in baselines if r['region']==region and r['condition']==cond and r['policy']=='primary' and r['window']=='pretrial_250_50ms') for cond in ['Go','Miss','Passive']]
    data.append([region]+[f"{float(r['raw']):.2f} / {float(r['author']):.2f}" for r in rr])
y=table(data,y,[45,160,160,WIDTH-365])
y=para('Window: -250 to -50 ms, spikes/s, on matched trials before the separate pre-trial quiet filter. That quiet filter changes primary Passive estimates from 2.29 to 2.20 in VISp, 4.76 to 4.56 in LGd, and 4.83 to 4.74 in LP. The -200 to 0 ms engagement and legacy -100 to 0 ms estimands are separately supplied.',y,SMALL)
c.showPage()

y=header('5  Sensitivity results and example-selection decisions')
y=image('population_sensitivity',y,177)
y=para('Dots span 21 matching seeds, not confidence limits for independent animals. The common-cohort primary and joint-contrast policies use identical neuron memberships. Equal-mouse bootstrap summaries are supplied separately and do not substitute for the original nested ANOVA.',y,CAPTION)
data=[['Case','Discovery / evaluation evidence','Final decision'],
      ['SUB 594','Action EV 7.65% / 8.23%; sparse Correct contra n=5','Retain; limited display sample'],
      ['SUB 767','Action EV 5.03% / 0.55%; Correct contra n=23; uncertain Miss visual response','Alternative, not established as cleaner'],
      ['VISpm 1145','Contra Vision 24.66% / 32.43%; supplementary late Action 11.04% / 11.18%','Select 1145 over 1097'],
      ['VISpm 1097','Late Action 0% / 0%; strong visual response alone','Not the shared late-movement example'],
      ['ZI 791','Choice EV 15.95% / 5.31%; strong contra, weak ipsi movement response','Retain'],
      ['CP 1025','Choice EV 1.04% / 1.62%; contra suppression','Reject as validated bilateral Choice example'],
      ['CP 1217','Choice EV 2.92% / -0.56%','Keep visibly unconfirmed; no test-driven replacement']]
y=table(data,y,[74,254,WIDTH-328])
y=heading('Executed model specification',y-1)
y=para('Python built the event design and pooled covariance bases; native MATLAB/glmnet fitted 12,164 discovery-eligible neurons, of which 3,493 passed full-model CV. Original windows are Vision [-50,400) ms and Action/Choice [-250,25) ms, in 5 ms bins. Elastic-net alpha=0.5 and lambda=0.5 were used; fivefold full-model and tenfold residual-kernel CV selected component prefixes.',y)
y=para('The supplementary VISpm model extends Action/Choice to +150 ms and evaluates late responses only before stimulus+400 ms. It is an additional phenotype check, not the original pre-movement Choice test. Direct lambda fits and author-style automatic-path interpolation were checked for 14 cells with no Choice-threshold classification changes, conditional on the audited bases.',y,SMALL)
c.showPage()

y=header('6  Reproduction status and remaining limits')
y=para('<b>Verified primitives.</b> Raw archive MD5 was rechecked; 1,159 source assets/arrays were hashed. Source behavioral/unit mask vectors match exactly. Native MATLAB comparisons give maximum errors of 5.8e-14 for covariance RRR, 4.4e-14 for predictor design and 2.8e-17 for smoothing. Raw-count spot checks span all 39 sessions; independent CDF binning reproduces all eight plotted Figure 4 means and SEM within 1e-4 spikes/s.',y)
y=para('<b>Implemented with specified departures.</b> The author-method RRR and nested tests ran, with discovery-only eligibility, a new CV split and direct lambda solution. Shared bases are learned on all odd data and are not inner-fold-crossvalidated, following the author approach; even trials are excluded. The late VISpm model is supplementary. These choices do not establish numerical identity to the original fit.',y)
y=heading('Printed full-model counts and the released inclusion vectors',y-1)
data=[['Area','Paper ED6a','Released masks, all 39','Difference']]
for r in counts:data.append([r['region'],r['paper_ED6a_full_model_neurons'],r['released_mask_all39_neurons'],r['difference']])
y=table(data,y,[70,130,200,WIDTH-400])
y=para('This compares printed full-model counts with regional totals of the released vectors, not with the matched population cohort. Exact final unit membership remains unresolved. Likewise, Radnitz_2017-01-08 has exactly 10 matched trials: retaining it gives 35 sessions; a strict >10 boundary gives 34. Methods says to exclude fewer than 10. No session was removed merely to force the published count.',y,SMALL)
y=para('<b>Not independently recovered or rerun.</b> Original example-cell identities, original random matching draws, the exact 34-session list, identical per-panel PSTH settings, paper-wide 0.33% false-positive calibration and the original nested ANOVA. The author smoothing code has one-bin look-ahead; strict-causal baseline sensitivity is reported. Neurons are nested in mice; Passive follows the task. Prospective blinding and causal conclusions are not claimed. Seven Choice examples are evaluation-confirmed; one fails.',y,SMALL)
y=heading('Primary references and execution record',y-1)
y=para('Steinmetz NA et al. <i>Nature</i> 576, 266-273 (2019): <link href="https://doi.org/10.1038/s41586-019-1787-x">doi:10.1038/s41586-019-1787-x</link>. Data v2: <link href="https://doi.org/10.6084/m9.figshare.9598406">Figshare 9598406</link>. <link href="https://github.com/nsteinme/steinmetz-et-al-2019/tree/9a0bea8f33e4f43b4881c5e5756aad21cdbb9920">Author code, pinned commit 9a0bea8</link>. <link href="https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6913580/supplementaryFiles">Supplementary source archive</link>. MATLAB R2024b and the recorded glmnet build were executed. Corrected Python/MATLAB scripts, all selection/session tables, raw-baseline and seed results, validation logs and the executed notebook accompany this report. Programming and drafting used OpenAI Codex assistance.',y,SMALL)
c.save()
path=DEST/'Hasti_Ebrahimzadeh_Final_Scientific_Audit.pdf';path.write_bytes(stream.getvalue())
reader=PdfReader(path);assert len(reader.pages)==6
text='\n'.join(p.extract_text() for p in reader.pages)
for phrase in ['1217','1145','767','594','35 sessions','34','not claimed','3,493','12,164']:assert phrase in text,phrase
writer=PdfWriter()
for stem in ['figure_2abc','figure_4e','figure_5a','extended_data_6b','figure_2abc_SUB767_alternative','kernel_components','population_sensitivity','source_ED6b_comparison']:writer.append(FIG/f'{stem}.pdf')
with (DEST/'Final_High_Resolution_Figures.pdf').open('wb') as f:writer.write(f)
(WORK/'layout_audit.json').write_text(json.dumps({'pages':6,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'layout':layout},indent=2))
(WORK/'extracted_report.txt').write_text(text,encoding='utf-8')
print(path);print('Six report pages; eight standalone figure pages.')
