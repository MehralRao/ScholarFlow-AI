"""Deep literature review export; draft and final are separate, no LLM calls."""
import argparse
import hashlib
import json
import re
from pathlib import Path
from xml.sax.saxutils import escape
from datetime import datetime, timezone

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer
from core.report_generator import pdf_fonts, display_text

THEMES = {'methodology':'Methodologies and architectures', 'experimental_setup':'Datasets and experimental setup', 'performance':'Performance analysis', 'limitations':'Study limitations'}
NAVY = '#17364A'
TEAL = '#147D83'
PALE = '#EDF4F5'


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(result_path, review_path, final=False):
    result = load(result_path)
    if result.get('mode') != 'deep_research':
        raise ValueError('Expected repaired Deep Research results')
    review = load(review_path) if review_path.exists() else None
    if review and (review['session_id'] != result['session_id'] or review['result_hash'] != sha(result_path)):
        raise ValueError('Review belongs to different research data')
    if final and (not review or review['status'] != 'approved_for_export'):
        raise ValueError('Final export requires a completed review of these exact results')
    papers = {p['paper_id']: p for p in result['selected_papers']}
    refs = {pid: i for i, pid in enumerate(papers, 1)}
    metadata = {p['id']: p for p in result.get('ranked_papers', [])}
    evidence = {e['evidence_id']: e for e in result['evidence']}
    if len(evidence) != len(result['evidence']):
        raise ValueError('Duplicate evidence IDs')
    decisions = review.get('decisions', {}) if review else {}
    entries, rejected, pending = [], 0, 0
    seen = set()
    for i, f in enumerate(result['valid_findings'], 1):
        if f['finding_id'] in seen or f['paper_id'] not in papers or f['theme'] not in THEMES:
            raise ValueError('Invalid finding identity')
        seen.add(f['finding_id'])
        decision = decisions.get(str(i), {}).get('status', 'PENDING')
        if decision == 'REJECTED':
            rejected += 1
            continue
        if decision not in ('APPROVED', 'PENDING'):
            raise ValueError('Invalid review decision')
        if decision == 'PENDING':
            pending += 1
        if final and decision != 'APPROVED':
            raise ValueError('Final export cannot contain pending findings')
        citations = []
        for c in f['citations']:
            e = evidence.get(c['evidence_id'])
            if not e or e['paper_id'] != f['paper_id'] or e['page_number'] != c['page'] or not c['quote'].strip() or c['quote'] not in e['text']:
                raise ValueError('Invalid citation: ' + c['evidence_id'])
            citations.append({'label': f"[{refs[f['paper_id']]}, p. {c['page']}]", 'id': c['evidence_id'], 'text': c['quote']})
        if not citations or not f['claim'].strip():
            raise ValueError('Missing evidence or claim')
        entries.append({'theme': f['theme'], 'paper_id': f['paper_id'], 'claim': f['claim'], 'citations': citations, 'approved': decision == 'APPROVED', 'origin': f.get('origin','unknown'), 'prior': f.get('prior_review',{}).get('status') == 'APPROVED'})
    approved = sum(e['approved'] for e in entries)
    if final and not approved:
        raise ValueError('No approved findings to export')
    available = {(e['theme'],e['paper_id']) for e in entries}
    confirmed = {(e['theme'],e['paper_id']) for e in entries if e['approved']}
    total = len(papers)*len(THEMES)
    blocks = []
    def heading(t): blocks.append(('heading', t))
    def text(t): blocks.append(('text', t))
    def table(rows, widths): blocks.append(('table', (rows, widths)))
    heading('Abstract')
    text(f"This {'human-reviewed literature review' if final else 'preliminary literature review draft'} addresses the research objective below. The workflow processed {len(papers)} publications and retained {len(entries)} {'approved findings' if final else 'non-rejected evidence-linked candidates'}. Confirmed coverage is {len(confirmed)} of {total} paper-section combinations. Missing information is reported as an evidence gap, not as a scientific conclusion.")
    if not final:
        text('DRAFT - pending human review. Candidate statements are provisional, including any that were approved in an earlier version. Do not cite this draft as a validated literature review.')
    heading('1. Research objective')
    text(result['question'])
    heading('2. Literature search and review methodology')
    text('OpenAlex and arXiv discovery, title/DOI deduplication, MiniLM semantic ranking, eligible PDF extraction and Qdrant indexing were followed by section-focused hybrid retrieval, evidence-ID synthesis and semantic checks. Conservative safeguards and bounded extractive repair were applied. These procedures do not establish independent factual accuracy.')
    d=result.get('discovery',{})
    table([['Workflow metric','Count'],['Records retrieved',str(d.get('total_retrieved','Not recorded'))],['Unique publications',str(d.get('unique_count','Not recorded'))],['Processed papers',str(len(papers))],['Indexed chunks',str(result.get('index_info',{}).get('indexed_chunks','Not recorded'))],['Repair attempts',str(len(result.get('repair_attempts',{})))],['Excluded by safeguards / earlier review',str(len(result.get('issues',[])))]],[.72,.28])
    heading('3. Selected publications')
    table([['Reference / publication','Relevance']]+[[f'[{refs[pid]}] {p["title"]}',str(p.get('relevance_score','N/A'))] for pid,p in papers.items()],[.82,.18])
    for n,(theme,label) in enumerate(THEMES.items(),4):
        heading(f'{n}. {label}')
        for pid,p in papers.items():
            group=[e for e in entries if e['paper_id']==pid and e['theme']==theme]
            blocks.append(('sub',f'[{refs[pid]}] {p["title"]}'))
            if not group:
                text('No eligible finding retained for this paper and section. Further source inspection is required.')
            for e in group:
                labels=' '.join(dict.fromkeys(c['label'] for c in e['citations']))
                status='Approved in current review' if e['approved'] else ('Pending; earlier approval recorded' if e['prior'] else 'Pending review')
                blocks.append(('note', status+' | '+e['origin'].replace('_',' ')))
                text(e['claim']+' '+labels)
    heading('8. Comparative evidence coverage')
    rows=[['Research theme']+[f'[{refs[pid]}]' for pid in papers]]
    for t,label in THEMES.items():
        rows.append([label]+['Approved' if (t,pid) in confirmed else 'Provisional' if (t,pid) in available else 'Gap' for pid in papers])
    table(rows,[.40]+[.60/len(papers)]*len(papers))
    text('This matrix compares evidence availability, not scientific performance. Cross-study rankings are not inferred without comparable metrics, datasets and test conditions.')
    heading('9. Research gaps and future work')
    for t,label in THEMES.items():
        for pid in papers:
            if (t,pid) not in confirmed:
                text(f'[{refs[pid]}] {label}: '+('candidate exists but requires review.' if (t,pid) in available else 'no eligible candidate retained; targeted full-text inspection is needed.'))
    text('These are gaps in the retrieved evidence and review process, not proof of open problems in the scientific literature. Additional papers and independently checked results would be needed for a comprehensive comparison.')
    heading('10. Conclusion')
    text(f'{approved} finding(s) approved in the current review; {pending} pending; {rejected} rejected. The requested research comparison is limited to the evidence documented above. No unsupported performance ranking or study limitation is inferred.')
    heading('11. References')
    for pid,p in papers.items():
        m=metadata.get(pid,{})
        authors=m.get('authors') or []
        authors=', '.join(str(a) for a in authors) if isinstance(authors,list) else str(authors)
        text(f'[{refs[pid]}] '+(authors+'. ' if authors else '')+p['title']+'.')
        url=p.get('pdf_url') or m.get('landing_url') or m.get('doi')
        if url: text('Source: '+str(url))
    heading('Appendix A. Evidence audit')
    for i,e in enumerate(entries,1):
        blocks.append(('sub',f'Finding {i} | '+('Approved' if e['approved'] else 'Pending review')))
        text(e['claim'])
        for c in e['citations']:
            blocks.append(('note',c['id']+' '+c['label']+' | Original extracted evidence (typographic normalization only)'))
            text(c['text'])
    return {'title':result['question'], 'status':'FINAL - HUMAN REVIEW COMPLETED' if final else 'DRAFT - NOT HUMAN VERIFIED', 'blocks':blocks, 'approved':approved, 'pending':pending, 'gaps':total-len(available), 'confirmed_gaps':total-len(confirmed)}


def export_pdf(report,path):
    pdf_fonts()
    C=colors.HexColor
    styles={k:ParagraphStyle(k,fontName='SFBold' if k in ('title','heading','sub','thead') else 'SFRegular',fontSize=size,leading=leading,textColor=C(col),spaceBefore=before,spaceAfter=after,keepWithNext=k in ('heading','sub','note')) for k,size,leading,col,before,after in [('title',20,26,NAVY,0,10),('heading',13,17,NAVY,12,5),('sub',10,14,TEAL,6,3),('text',10,15,NAVY,0,6),('note',9,13,'#536875',0,4),('cell',9,13,NAVY,0,0),('thead',9,13,'#FFFFFF',0,0)]}
    def p(t,s='text'): return Paragraph(escape(display_text(t)),styles[s])
    w=A4[0]-108
    story=[p('SCHOLARFLOW AI / DEEP RESEARCH','sub'),p(report['title'],'title'),p(report['status'],'sub')]
    for kind,value in report['blocks']:
        if kind=='table':
            rows,widths=value
            t=Table([[p(x,'thead' if i==0 else 'cell') for x in row] for i,row in enumerate(rows)],colWidths=[w*x for x in widths],repeatRows=1,hAlign='LEFT')
            t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),C(NAVY)),('ROWBACKGROUNDS',(0,1),(-1,-1),[C(PALE),colors.white]),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5)]))
            story.extend([t,Spacer(1,6)])
        else: story.append(p(value,kind))
    def footer(canvas,doc):
        canvas.saveState();canvas.setFont('SFRegular',8);canvas.setFillColor(C('#536875'));canvas.drawString(54,28,'ScholarFlow AI | '+report['status']);canvas.drawRightString(A4[0]-54,28,str(doc.page));canvas.restoreState()
    SimpleDocTemplate(str(path),pagesize=A4,leftMargin=54,rightMargin=54,topMargin=50,bottomMargin=50).build(story,onFirstPage=footer,onLaterPages=footer)


def export_word(report,path):
    doc=Document(); sec=doc.sections[0]
    sec.page_width=Inches(8.27);sec.page_height=Inches(11.69)
    sec.left_margin=sec.right_margin=Inches(.75);sec.top_margin=sec.bottom_margin=Inches(.7)
    normal=doc.styles['Normal'];normal.font.name='Calibri';normal.font.size=Pt(11);normal.paragraph_format.space_after=Pt(5)
    for name,size,col in [('Heading 1',14,NAVY),('Heading 2',11,TEAL)]:
        s=doc.styles[name];s.font.name='Calibri';s.font.size=Pt(size);s.font.color.rgb=RGBColor.from_string(col[1:])
    sec.header.paragraphs[0].text='SCHOLARFLOW AI / DEEP RESEARCH'
    footer=sec.footer.paragraphs[0];footer.text=report['status']+' | Page '
    field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
    doc.add_heading(display_text(report['title']),0);doc.add_paragraph(report['status'])
    for kind,value in report['blocks']:
        if kind=='heading': doc.add_heading(display_text(value),1)
        elif kind=='sub': doc.add_heading(display_text(value),2)
        elif kind=='table':
            rows,widths=value;t=doc.add_table(rows=0,cols=len(widths));t.style='Light Shading Accent 1';t.autofit=False
            for c,w in zip(t.columns,widths): c.width=Inches(6.77*w)
            for i,row in enumerate(rows):
                r=t.add_row();props=r._tr.get_or_add_trPr();props.append(OxmlElement('w:cantSplit'))
                if i==0: props.append(OxmlElement('w:tblHeader'))
                for cell,v,w in zip(r.cells,row,widths): cell.width=Inches(6.77*w);cell.text=display_text(v)
        else:
            p=doc.add_paragraph(display_text(value))
            if kind=='note':
                p.paragraph_format.keep_with_next=True
                for r in p.runs:r.italic=True;r.font.size=Pt(9);r.font.color.rgb=RGBColor.from_string('536875')
    doc.save(path)


def main():
    parser=argparse.ArgumentParser(); modes=parser.add_mutually_exclusive_group();modes.add_argument('--review',action='store_true');modes.add_argument('--final',action='store_true');args=parser.parse_args()
    from config import DATA_DIR, REPORTS_DIR
    session=(DATA_DIR/'active_automated_session.txt').read_text().strip()
    if not re.fullmatch(r'[a-f0-9]{32}',session): raise ValueError('Invalid session ID')
    result=DATA_DIR/'deep_research'/f'{session}.json';review=DATA_DIR/'deep_final_reviews'/f'{session}.json'
    if load(result)['session_id']!=session: raise ValueError('Session mismatch')
    if args.review:
        from agents.human_review import run_human_review
        review.parent.mkdir(parents=True,exist_ok=True)
        run_human_review(result,review)
        return
    report=prepare(result,review,args.final)
    folder=REPORTS_DIR/session/'deep';folder.mkdir(parents=True,exist_ok=True)
    stem='Literature_Review_Final' if args.final else 'Literature_Review_Draft'
    pdf=folder/(stem+'.pdf');word=folder/(stem+'.docx')
    export_pdf(report,pdf);export_word(report,word)
    import pymupdf
    with pymupdf.open(pdf) as d:
        extracted=''.join(p.get_text() for p in d)
        if not extracted.strip() or '\x00' in extracted or '\ufffd' in extracted: raise ValueError('PDF text extraction check failed')
        print('PDF pages:',len(d))
    Document(word)
    print('DEEP REPORT EXPORT: SUCCESS');print('Status:',report['status']);print('Approved in current review:',report['approved']);print('Pending candidates:',report['pending']);print('Candidate coverage gaps:',report['gaps']);print('Confirmed coverage gaps:',report['confirmed_gaps']);print('PDF:',pdf);print('Word:',word)

if __name__=='__main__': main()
