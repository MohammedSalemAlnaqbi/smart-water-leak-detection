"""Build the editable report from reviewed prose and actual results. Run with bundled Python."""
from pathlib import Path
import re,json,csv
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,PageBreak,Image,Table,TableStyle,KeepTogether
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from xml.sax.saxutils import escape

ROOT=Path(__file__).resolve().parents[1]; DOCS=ROOT/'report'; OUT=ROOT/'results'
text=(DOCS/'report_source.md').read_text(encoding='utf8')
audit=json.loads((OUT/'audit.json').read_text());metrics=json.loads((OUT/'metrics.json').read_text())
word_count=len(re.findall(r'\b[\w-]+\b',text.split('## 1 Introduction')[1].split('## References')[0]))
doc=Document();sec=doc.sections[0]
sec.top_margin=sec.bottom_margin=sec.left_margin=sec.right_margin=Inches(1)
sec.page_width=Inches(8.5);sec.page_height=Inches(11)
for name in ['Normal','Title','Heading 1','Heading 2','Heading 3','Caption']:
    st=doc.styles[name];st.font.name='Times New Roman';st.font.color.rgb=RGBColor(0,0,0)
    st.font.size=Pt(12 if name=='Normal' else 18 if name=='Title' else 15 if name=='Heading 1' else 13 if name.startswith('Heading') else 10)
    st.paragraph_format.space_after=Pt(6)
doc.styles['Normal'].paragraph_format.line_spacing=1.1
for b in doc.styles['Title'].element.xpath('./w:pPr/w:pBdr'): b.getparent().remove(b)
footer=sec.footer.paragraphs[0];footer.alignment=1
fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');footer._p.append(fld)
styles=getSampleStyleSheet()
styles.add(ParagraphStyle('Body',fontName='Times-Roman',fontSize=12,leading=15,spaceAfter=7))
styles.add(ParagraphStyle('TitleCustom',fontName='Times-Bold',fontSize=20,leading=25,spaceAfter=20))
styles.add(ParagraphStyle('H1',fontName='Times-Bold',fontSize=15,leading=19,spaceBefore=15,spaceAfter=8,keepWithNext=True))
styles.add(ParagraphStyle('H2',fontName='Times-Bold',fontSize=13,leading=16,spaceBefore=11,spaceAfter=6,keepWithNext=True))
styles.add(ParagraphStyle('SmallCustom',fontName='Times-Roman',fontSize=10,leading=12,spaceAfter=8))
styles.add(ParagraphStyle('Reference',fontName='Times-Roman',fontSize=12,leading=15,spaceAfter=7,leftIndent=18,firstLineIndent=-18))
story=[]
def paragraph(s,style='Body'):
    # Long URLs need line-breaking support. Actual source strings remain intact in the DOCX.
    return Paragraph(escape(s),styles[style])
def body(s): doc.add_paragraph(s);story.append(paragraph(s))
def reference(s):
    italic_parts=['Sustainable Cities and Society, 94','Water, 17','Smart Cities, 8','Smart Cities, 9','Journal of Sensor and Actuator Networks, 12','Smart water leak detection dataset','DEWA achieves 100% smart water meter installation in Dubai','2026 United Nations Water Conference']
    p=doc.add_paragraph();p.paragraph_format.left_indent=Inches(.25);p.paragraph_format.first_line_indent=Inches(-.25)
    p.paragraph_format.keep_together=True
    matched=next((x for x in italic_parts if x in s),None)
    if matched:
        first,last=s.split(matched,1);p.add_run(first);p.add_run(matched).italic=True;p.add_run(last)
        html=escape(first)+'<i>'+escape(matched)+'</i>'+escape(last)
    else:p.add_run(s);html=escape(s)
    story.append(Paragraph(html,styles['Reference']))
def table(title,heads,rows,widths=None):
    doc.add_heading(title,2);story.append(paragraph(title,'H2'))
    t=doc.add_table(rows=1,cols=len(heads));t.style='Table Grid'
    for c,h in zip(t.rows[0].cells,heads):c.text=str(h)
    trPr=t.rows[0]._tr.get_or_add_trPr();repeat=OxmlElement('w:tblHeader');trPr.append(repeat)
    for row in rows:
        for c,v in zip(t.add_row().cells,row):c.text=str(v)
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                for run in p.runs:run.font.size=Pt(9)
    data=[[paragraph(str(v),'SmallCustom') for v in row] for row in [heads]+rows]
    tb=Table(data,colWidths=widths,repeatRows=1,hAlign='LEFT')
    tb.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e8eeee')),('GRID',(0,0),(-1,-1),.4,colors.HexColor('#d9d9d9')),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
    story.extend([tb,Spacer(1,10)])
def image(name,caption):
    path=OUT/'figures'/name
    if not path.exists():return
    doc.add_picture(str(path),width=Inches(5.4 if name=='confusion_matrix.png' else 6.3));doc.add_paragraph(caption,'Caption')
    from PIL import Image as PI
    with PI.open(path) as im:w,h=im.size
    target_width=390 if name=='confusion_matrix.png' else 450
    story.extend([Image(str(path),width=target_width,height=target_width*h/w),paragraph(caption,'SmallCustom')])

doc.add_paragraph('ADSM',style='Title');doc.add_paragraph('Master of Science in Business Analytics')
doc.add_paragraph('Smart water consumption and leakage detection',style='Title')
for s in ['AIM 8920 Applied Project','Final project report for review','Student: Mohammed Salem Alnaqbi','Student ID: 215771','Instructor: Dr. Ahmed Dabbagh','Fall 2026','Main prose word count: '+str(word_count)+' (excluding executive summary, references and appendices)']:
    doc.add_paragraph(s)
story.extend([paragraph('ADSM','TitleCustom'),paragraph('Smart water consumption and leakage detection','TitleCustom')])
for s in ['AIM 8920 Applied Project','Final project report for review','Mohammed Salem Alnaqbi / 215771','Instructor: Dr. Ahmed Dabbagh','Fall 2026',f'Main prose word count: {word_count}']:
    story.append(paragraph(s))
doc.add_page_break();story.append(PageBreak());in_references=False
for block in text.split('\n\n'):
    block=block.strip()
    if not block or block.startswith('# '):continue
    if block.startswith('## '):
        title=block[3:]
        in_references=title=='References'
        if title.startswith('1 Introduction') or title=='References':
            doc.add_page_break();story.append(PageBreak())
        doc.add_heading(title,1);story.append(paragraph(title,'H1'))
    elif block.startswith('### '):
        title=block[4:];doc.add_heading(title,2);story.append(paragraph(title,'H2'))
    else:
        if in_references:reference(block)
        else:body(block)
    if block.startswith('### 3.1 '):
        table('Table 1 Data framework',['Item','Project decision'],[
            ['Source and owner','Talha97s, Kaggle Smart Water Leak Detection Dataset'],['Licence and classification','MIT in publisher metadata; public synthetic source'],
            ['Fields','Six sensor inputs; Leakage_Flag target; location used for group splitting and filters'],['Quality','Check missingness, uniqueness, ranges, units and label validity'],['Privacy','No real customer data; GPS locations are simulated'],['Lineage','Original unit-labelled CSV retained; SHA-256 in results/audit.json']], [115,350])
    if block.startswith('### 3.3 '):
        table('Table 2 Input features',['Feature','Unit','Role'],[[f,u,'Sensor input'] for f,u in zip(audit['features'],['PSI','L/min','C','mm/s','RPM','hours'])],[205,70,190])
    if block.startswith('### 3.4 '):
        table('Table 3 Grouped evaluation split',['Split','Rows','Leak labels','Locations'],[[k,v['rows'],v['positive'],v['locations']] for k,v in audit['split'].items()],[160,100,100,105])
    if block.startswith('### 4.1 '):image('distributions.png','Figure 1 Sensor distributions by synthetic label. Source: project analysis of Talha97s (2026).')
    if block.startswith('### 4.3 '):
        table('Table 4 Held-out test comparison',['Model','Precision','Recall','F1','FPR'],[[k,*[f'{v[x]:.4f}' for x in ['precision','recall','f1','false_positive_rate']]] for k,v in metrics['test'].items()],[145,80,80,80,80])
        image('confusion_matrix.png','Figure 2 XGBoost test confusion matrix at threshold 0.5. Source: project test output.')
    if block.startswith('### 4.5 '):image('importance.png','Figure 3 Validation feature permutation importance. Source: project analysis.')
    if block.startswith('### 5.1 '):
        table('Table 5 Dashboard interface sketch',['Screen area','User interaction'],[['Test performance','Read frozen recall, precision, F1 and false-positive rate'],['Explorer','Filter zone, dataset split and alert status; adjust an exploratory threshold'],['Charts','Compare pressure and flow; inspect model drivers'],['Inspection queue','Review a paginated list and export filtered CSV'],['Single reading','Enter six sensor values and obtain a possible-leak score'],['Evidence','Compare all models and inspect test errors']],[150,315])
        image('dashboard_sketch.png','Figure 4 Interface schematic of the implemented dashboard. This is a sketch, not a browser screenshot.')

doc.save(DOCS/'Final_Project_Report.docx')
def footer_pdf(canvas,document):
    canvas.setFont('Times-Roman',9);canvas.drawCentredString(306,35,str(document.page))
SimpleDocTemplate(str(DOCS/'Final_Project_Report.pdf'),pagesize=(612,792),rightMargin=72,leftMargin=72,topMargin=60,bottomMargin=58).build(story,onFirstPage=footer_pdf,onLaterPages=footer_pdf)
(DOCS/'report_word_count.json').write_text(json.dumps({'main_prose_words':word_count,'excludes':['executive summary','references','appendices','tables and captions'],'status':'Review draft; reconcile cover and faculty feedback before submission'},indent=2))
print('Report created. Main prose words:',word_count)
