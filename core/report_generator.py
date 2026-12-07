"""ScholarFlow report generation. Uses only human-approved research claims."""
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

import reportlab
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, KeepTogether, PageBreak)

NAVY = '#17364A'
TEAL = '#147D83'
INK = '#243746'
MUTED = '#536875'
PALE = '#EDF4F5'
RULE = '#D5E1E5'
DASHES = '\u2010\u2011\u2012\u2013\u2014\u2212'


def display_text(value):
    # Typography only: do not alter the underlying stored claims or evidence.
    return str(value).translate(str.maketrans({c: '-' for c in DASHES}))


def normalize_text(text):
    return ' '.join(text.lower().split())


def date_label(value):
    try:
        return datetime.fromisoformat(value.replace('Z', '+00:00')).strftime('%d %B %Y')
    except (ValueError, AttributeError):
        return 'Date unavailable'


def prepare_report(result_path, review_path):
    raw = Path(result_path).read_bytes()
    result = json.loads(raw)
    review = json.loads(Path(review_path).read_text(encoding='utf-8'))
    if hashlib.sha256(raw).hexdigest() != review['result_hash']:
        raise ValueError('Research results changed after approval.')
    if result['session_id'] != review['session_id']:
        raise ValueError('Session mismatch.')
    if review['status'] != 'approved_for_export':
        raise ValueError('Complete human review before exporting.')

    findings = result['valid_findings']
    approved, rejected = [], 0
    for i, finding in enumerate(findings, 1):
        decision = review['decisions'].get(str(i), {})
        if decision.get('status') == 'APPROVED':
            approved.append((i, finding))
        elif decision.get('status') == 'REJECTED':
            rejected += 1
        else:
            raise ValueError(f'Finding {i} has a pending decision.')
    if not approved:
        raise ValueError('No approved findings.')

    evidence = {e['evidence_id']: e for e in result['evidence']}
    metadata = {p['id']: p for p in result.get('ranked_papers', [])}
    refs = {}
    entries = []
    for i, finding in approved:
        labels, quotes = [], []
        if not finding.get('citations'):
            raise ValueError('Approved finding has no citations.')
        for citation in finding['citations']:
            eid = citation['evidence_id']
            source = evidence.get(eid)
            quote = citation['quote']
            if not source or not quote.strip() or normalize_text(quote) not in normalize_text(source['text']):
                raise ValueError(f'Invalid supporting quotation: {eid}')
            pid = source['paper_id']
            if pid not in refs:
                p = metadata.get(pid, {})
                refs[pid] = dict(number=len(refs)+1, title=source['title'],
                                 authors=p.get('authors') or [], year=source.get('year'),
                                 url=source.get('source_url'), doi=source.get('doi'))
            label = f"[{refs[pid]['number']}, p. {source['page_number']}]"
            if label not in labels:
                labels.append(label)
            quotes.append(f'Evidence {eid} {label}: "{quote}"')
        entries.append(dict(id=i, claim=finding['claim']+' '+' '.join(labels), quotes=quotes))

    selected = result.get('selected_papers', [])
    coverage = f'{len(refs)} of {len(selected)} processed papers represented in approved findings.'
    incomplete = len(refs) < len(selected)
    discovery = result.get('discovery', {})
    index = result.get('index_info', {})
    metrics = [
        ('Publications retrieved', discovery.get('total_retrieved', 0)),
        ('Unique publications', discovery.get('unique_count', 0)),
        ('Duplicates removed', discovery.get('duplicates_removed', 0)),
        ('Documents processed', len(selected)),
        ('PDF pages processed', sum(p.get('pages', 0) for p in selected)),
        ('Indexed chunks', index.get('indexed_chunks', 0)),
        ('Evidence passages', len(evidence)),
        ('Generation attempts', result.get('attempts', 0)),
        ('Automated findings', len(findings)),
        ('Human-approved findings', len(approved)),
        ('Human-rejected findings', rejected),
        ('Pending findings', 0),
    ]
    publication_rows = [['Publication / year', 'Relevance', 'Approved coverage']]
    for p in selected:
        score = p.get('relevance_score')
        publication_rows.append([f"{p['title']} ({p.get('year') or 'n.d.'})",
                                 f'{score:.4f}' if isinstance(score, (int, float)) else 'N/A',
                                 'Included' if p['paper_id'] in refs else 'Not represented'])
    reference_lines = []
    for r in refs.values():
        authors = ', '.join(r['authors'])
        reference_lines.append(f"[{r['number']}] " + (authors+'. ' if authors else '') +
                               (f"({r['year']}). " if r['year'] else '') + r['title']+'.')
        if r['doi']:
            reference_lines.append('DOI: '+r['doi'])
        if r['url']:
            reference_lines.append('Source: '+r['url'])
    objective = result['question']
    limits = [coverage]
    if incomplete:
        limits.append('The requested multi-paper comparison remains incomplete; no conclusions are inferred for papers without approved findings.')
    limits.extend([
        f"Automated workflow status: {result['status']}. {rejected} finding(s) excluded during human review.",
        'This report contains only approved claims. It does not infer additional performance results, research gaps or study limitations from missing evidence.',
        'Discovery and PDF eligibility restrict coverage. Automated verification is not independent scientific validation; this is not an exhaustive systematic review.'
    ])
    if discovery.get('errors'):
        limits.append('At least one discovery source returned an error.')
    if result.get('processing_errors'):
        limits.append('At least one attempted document could not be processed.')
    if result.get('issues'):
        limits.append(f"{len(result['issues'])} automated validation issue(s) remained in the final run (may include multiple issues for one finding).")
    # sections stays compatible with the existing evaluator.
    sections = [
        ('1. Research Objective', [objective]),
        ('2. Executive Summary', [entries[0]['claim'], coverage,
          'The scope is limited to human-approved evidence.']),
        ('3. Research Methodology', [
            'Discovery: OpenAlex and arXiv; title/DOI deduplication and MiniLM semantic ranking.',
            'Evidence processing: eligible PDFs, page-level text extraction, overlapping chunks and Qdrant vector retrieval.',
            'Synthesis: LangGraph planning, citation validation, semantic verification, bounded revision and human approval.'
        ]),
        ('4. Selected Publications', [' | '.join(r) for r in publication_rows[1:]]),
        ('5. Approved Research Findings', [x for e in entries for x in [e['claim'], *e['quotes']]]),
        ('6. Research Coverage and Limitations', limits),
        ('7. Workflow and Review Statistics', [f'{k}: {v}' for k,v in metrics]),
        ('8. References', reference_lines)
    ]
    title = objective.rstrip('.?')
    if len(title) > 105:
        title = title.split(',')[0]
        if len(title) > 105:
            title = title[:102].rsplit(' ', 1)[0] + '...'
    return dict(title=title, subtitle='Human-reviewed research brief',
                session_id=result['session_id'], reviewed_at=review.get('updated_at', ''),
                approved_count=len(approved), rejected_count=rejected, sections=sections,
                entries=entries, publications=publication_rows, metrics=metrics,
                coverage=coverage, incomplete=incomplete, reference_count=len(refs),
                selected_count=len(selected))


def pdf_fonts():
    win = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts'
    vera = Path(reportlab.__file__).parent / 'fonts'
    choices = [(win/'arial.ttf', win/'arialbd.ttf'),
               (Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'), Path('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf')),
               (vera/'Vera.ttf', vera/'VeraBd.ttf')]
    for regular, bold in choices:
        if regular.exists() and bold.exists():
            pdfmetrics.registerFont(TTFont('SFRegular', str(regular)))
            pdfmetrics.registerFont(TTFont('SFBold', str(bold)))
            return
    raise FileNotFoundError('No suitable PDF font found.')


def export_pdf(report, output_path):
    pdf_fonts()
    C = colors.HexColor
    styles = {
        'brand': ParagraphStyle('Brand', fontName='SFBold', fontSize=10, leading=13, textColor=C(TEAL), spaceAfter=8),
        'title': ParagraphStyle('Title', fontName='SFBold', fontSize=20, leading=25, textColor=C(NAVY), spaceAfter=10),
        'meta': ParagraphStyle('Meta', fontName='SFRegular', fontSize=9, leading=13, textColor=C(MUTED), spaceAfter=5),
        'heading': ParagraphStyle('Heading', fontName='SFBold', fontSize=12, leading=16, textColor=C(NAVY), spaceBefore=9, spaceAfter=5, keepWithNext=True),
        'body': ParagraphStyle('Body', fontName='SFRegular', fontSize=10, leading=13, textColor=C(INK), spaceAfter=5),
        'claim': ParagraphStyle('Claim', fontName='SFBold', fontSize=10, leading=14, textColor=C(NAVY), spaceAfter=5),
        'quote': ParagraphStyle('Quote', fontName='SFRegular', fontSize=9, leading=13, textColor=C(MUTED), spaceAfter=0),
        'cell': ParagraphStyle('Cell', fontName='SFRegular', fontSize=9, leading=12, textColor=C(INK)),
        'thead': ParagraphStyle('TableHead', fontName='SFBold', fontSize=9, leading=12, textColor=colors.white),
        'kpi': ParagraphStyle('KPI', fontName='SFBold', fontSize=19, leading=23, textColor=C(NAVY)),
    }
    def p(text, style='body'):
        return Paragraph(escape(display_text(text)), styles[style])
    W = A4[0]-108
    def table(rows, widths):
        data = [[p(x, 'thead' if i == 0 else 'cell') for x in row] for i,row in enumerate(rows)]
        t = Table(data, colWidths=widths, repeatRows=1, hAlign='LEFT')
        t.setStyle(TableStyle([
            ('BACKGROUND',(0,0),(-1,0),C(NAVY)), ('ROWBACKGROUNDS',(0,1),(-1,-1),[C(PALE), colors.white]),
            ('VALIGN',(0,0),(-1,-1),'TOP'), ('LEFTPADDING',(0,0),(-1,-1),8), ('RIGHTPADDING',(0,0),(-1,-1),8),
            ('TOPPADDING',(0,0),(-1,-1),4), ('BOTTOMPADDING',(0,0),(-1,-1),4),
            ('LINEBELOW',(0,0),(-1,0),0.5,C(NAVY)), ('LINEBELOW',(0,-1),(-1,-1),0.5,C(RULE))]))
        return t
    kpis = [(dict(report['metrics']).get('Publications retrieved',0),'Records retrieved'),
            (report['approved_count'],'Approved findings'),
            (f"{report['reference_count']}/{report['selected_count']}",'Paper coverage')]
    t = Table([[[p(v,'kpi'),p(label,'cell')] for v,label in kpis]], colWidths=[W/3]*3)
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),C(PALE)), ('VALIGN',(0,0),(-1,-1),'TOP'),
                           ('LEFTPADDING',(0,0),(-1,-1),12),('TOPPADDING',(0,0),(-1,-1),10),('BOTTOMPADDING',(0,0),(-1,-1),10),
                           ('LINEBEFORE',(1,0),(-1,0),1,colors.white)]))
    story = [p('SCHOLARFLOW AI  /  RESEARCH INTELLIGENCE','brand'),p(report['title'],'title'),
             p(f"{report['subtitle']}  |  Reviewed {date_label(report['reviewed_at'])}",'meta'),t,Spacer(1,5)]
    for idx,(heading, paragraphs) in enumerate(report['sections']):
        # The findings start a fresh page for clear separation from the workflow overview.
        if idx == 4:
            story.append(PageBreak())
            story.append(p('EVIDENCE & REVIEW','brand'))
        story.append(p(heading,'heading'))
        if idx == 3:
            story.append(table(report['publications'],[W*.61,W*.16,W*.23]))
        elif idx == 4:
            for i, e in enumerate(report['entries'],1):
                story.append(p(f'Finding {i}  |  Approved','meta'))
                story.append(p(e['claim'],'claim'))
                for quote in e['quotes']:
                    q = Table([[p(quote,'quote')]],colWidths=[W])
                    q.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),C(PALE)),('LINEBEFORE',(0,0),(0,0),2,C(TEAL)),
                                           ('LEFTPADDING',(0,0),(-1,-1),10),('RIGHTPADDING',(0,0),(-1,-1),10),
                                           ('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7)]))
                    story.extend([q,Spacer(1,5)])
        elif idx == 6:
            m=report['metrics']; half=(len(m)+1)//2
            rows=[['Metric','Count','Metric','Count']]
            for i in range(half):
                other=m[i+half] if i+half<len(m) else ('','')
                rows.append([*m[i],*other])
            story.append(table(rows,[W*.37,W*.13,W*.37,W*.13]))
        else:
            story.extend(p(x) for x in paragraphs)
    def footer(canvas, doc):
        canvas.saveState(); width,height=A4
        canvas.setStrokeColor(C(RULE)); canvas.line(48,36,width-48,36)
        canvas.setFont('SFRegular',8); canvas.setFillColor(C(MUTED))
        canvas.drawString(48,23,'ScholarFlow AI  |  Human-reviewed evidence')
        canvas.drawRightString(width-48,23,f'Page {doc.page}')
        canvas.restoreState()
    doc=SimpleDocTemplate(str(output_path),pagesize=A4,leftMargin=48,rightMargin=48,topMargin=44,bottomMargin=49,
                          title=display_text(report['title']),author='ScholarFlow AI')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)


def export_word(report, output_path):
    doc=Document(); section=doc.sections[0]
    section.page_width=Inches(8.27); section.page_height=Inches(11.69)
    section.top_margin=Inches(.66); section.bottom_margin=Inches(.68)
    section.left_margin=section.right_margin=Inches(.67)
    def rgb(h): return RGBColor.from_string(h.lstrip('#'))
    normal=doc.styles['Normal']; normal.font.name='Calibri'; normal.font.size=Pt(10.5); normal.font.color.rgb=rgb(INK)
    normal.paragraph_format.space_after=Pt(5); normal.paragraph_format.line_spacing=1.12
    for name,size,col in [('Title',22,NAVY),('Heading 1',13,NAVY)]:
        s=doc.styles[name]; s.font.name='Calibri'; s.font.size=Pt(size); s.font.bold=True; s.font.color.rgb=rgb(col)
        s.paragraph_format.space_before=Pt(9); s.paragraph_format.space_after=Pt(5)
    def text(value,style=None): return doc.add_paragraph(display_text(value),style)
    def shade(cell,fill):
        sh=OxmlElement('w:shd'); sh.set(qn('w:fill'),fill.lstrip('#')); cell._tc.get_or_add_tcPr().append(sh)
    def table(rows, fractions):
        t=doc.add_table(rows=0,cols=len(rows[0])); t.autofit=False
        width=6.93
        for j,f in enumerate(fractions): t.columns[j].width=Inches(width*f)
        for i,row in enumerate(rows):
            r=t.add_row(); trpr=r._tr.get_or_add_trPr(); trpr.append(OxmlElement('w:cantSplit'))
            if i==0: trpr.append(OxmlElement('w:tblHeader'))
            for j,x in enumerate(row):
                cell=r.cells[j]; cell.width=Inches(width*fractions[j]); shade(cell,NAVY if i==0 else PALE if i%2 else '#FFFFFF')
                p=cell.paragraphs[0]; p.paragraph_format.space_after=Pt(4); p.paragraph_format.space_before=Pt(4)
                run=p.add_run(display_text(x)); run.font.size=Pt(9); run.bold=i==0; run.font.color.rgb=rgb('#FFFFFF' if i==0 else INK)
        return t
    header=section.header.paragraphs[0]; r=header.add_run('SCHOLARFLOW AI  /  RESEARCH INTELLIGENCE'); r.font.size=Pt(9); r.font.bold=True; r.font.color.rgb=rgb(TEAL)
    footer=section.footer.paragraphs[0]; footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT
    r=footer.add_run('ScholarFlow AI  |  Human-reviewed evidence  |  Page '); r.font.size=Pt(8); r.font.color.rgb=rgb(MUTED)
    field=OxmlElement('w:fldSimple'); field.set(qn('w:instr'),'PAGE'); footer._p.append(field)
    doc.add_heading(display_text(report['title']),0)
    text(f"{report['subtitle']}  |  Reviewed {date_label(report['reviewed_at'])}")
    table([['Records retrieved','Approved findings','Paper coverage'],[dict(report['metrics']).get('Publications retrieved',0),report['approved_count'],f"{report['reference_count']}/{report['selected_count']}"]],[1/3]*3)
    for idx,(heading,paragraphs) in enumerate(report['sections']):
        h=doc.add_heading(heading,1)
        if idx==4: h.paragraph_format.page_break_before=True
        if idx==3: table(report['publications'],[.61,.16,.23])
        elif idx==4:
            for i,e in enumerate(report['entries'],1):
                p=text(f'Finding {i} | Approved'); p.paragraph_format.keep_with_next=True; p.runs[0].font.color.rgb=rgb(TEAL); p.runs[0].bold=True
                p=text(e['claim']); p.runs[0].bold=True; p.paragraph_format.keep_with_next=True
                for quote in e['quotes']:
                    p=text(quote); p.paragraph_format.left_indent=Inches(.17); p.runs[0].font.color.rgb=rgb(MUTED); p.runs[0].font.size=Pt(9)
        elif idx==6:
            m=report['metrics']; half=(len(m)+1)//2
            table([['Metric','Count','Metric','Count']]+[[*m[i],*(m[i+half] if i+half<len(m) else ('',''))] for i in range(half)],[.37,.13,.37,.13])
        else:
            for paragraph in paragraphs: text(paragraph)
    doc.core_properties.title=report['title']; doc.core_properties.author='ScholarFlow AI'
    doc.save(output_path)
