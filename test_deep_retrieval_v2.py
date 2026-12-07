"""ScholarFlow: hybrid section retrieval experiment, read-only vector access.
Scores and lexical signals are heuristics, not validated relevance or claims.
"""
import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from time import perf_counter
from config import DATA_DIR
from core import vector_store

POOL_SIZE = 20
KEEP = 3
THEMES = {
    'methodology': {
        'queries': ['proposed architecture network layers input features prediction outputs',
                    'algorithm implementation training objective loss function model design',
                    'proposed method equations optimization measurement correction'],
        'signals': [r'\b(?:architectures?|layers?|neural network|encoder|decoder)\b',
                    r'\b(?:input features?|output|pseudorange residuals?|feature vectors?)\b',
                    r'\b(?:loss function|gradient|backpropagation|optimization|optimizer)\b',
                    r'\b(?:algorithm|framework|implementation|permutation.invariant|training procedure)\b'],
    },
    'experimental_setup': {
        'queries': ['experimental setup dataset data collection training testing validation split',
                    'evaluation protocol test environment ground truth reference receiver sensors',
                    'experimental configuration hyperparameters baselines evaluation metrics'],
        'signals': [r'\b(?:datasets?|data collection|collected|recorded|test scenarios?)\b',
                    r'\b(?:training set|test set|validation set|training data|test data|testing data)\b',
                    r'\b(?:ground truth|reference trajectory|reference position|receiver|smartphone|sampling rate)\b',
                    r'\b(?:experimental setup|evaluation protocol|hyperparameters?|epochs?|batch size|learning rate)\b',
                    r'\b(?:baselines?|evaluation metrics?|compared against|comparison methods)\b'],
    },
    'performance': {
        'queries': ['experimental results quantitative evaluation error reduction compared with baseline',
                    'reported accuracy RMSE mean median horizontal vertical positioning error meters',
                    'results table numerical performance improvement percentage comparison'],
        'signals': [r'\b(?:rmse|mae|rms|mean error|median error|positioning error|localization error|accuracy)\b',
                    r'\b(?:outperform\w*|improv\w*|reduc\w*|achiev\w*|better than|lower than)\b',
                    r'\b(?:experimental results|evaluation results|performance evaluation|baseline\w*|table\s+[ivx\d]+)\b'],
    },
    'limitations': {
        'queries': ['limitations of the proposed method failure cases model weaknesses assumptions',
                    'future work unresolved problems generalization limitations computational cost',
                    'discussion challenges of our approach remaining limitations not evaluated'],
        'signals': [r'\b(?:limitations?|drawbacks?|weaknesses?|shortcomings?|failure cases?)\b',
                    r'\b(?:future work|future research|future studies|further investigation|remains to be)\b',
                    r'\b(?:cannot|unable to|fails? to|not evaluated|not considered|not addressed|not tested)\b',
                    r'\b(?:limited to|limited by|depends on|requires further|computational cost|computational complexity|generaliz\w*|generalis\w*)\b'],
    },
}
NUMERIC_RESULT = re.compile(r'(?<![\w.])\d+(?:\.\d+)?\s*(?:%|(?:m|cm|mm|meters?|metres?|seconds?|ms|dB)\b)', re.I)


def inspect_candidate(item, theme):
    text = ' '.join(item['text'].split())
    matches = [re.search(p, text, re.I) for p in THEMES[theme]['signals']]
    hits = [m.group(0) for m in matches if m]
    numerical = NUMERIC_RESULT.search(text)
    # A numeric value alone is not a measured result (e.g. a receiver specification).
    numerical_result_hint = theme == 'performance' and numerical is not None and len(hits) >= 1
    # Require at least one section cue; never fill slots with unrelated passages.
    if not hits:
        return None
    semantic = float(item['similarity_score'])
    if not math.isfinite(semantic):
        raise ValueError('Invalid similarity score')
    semantic = max(0.0, min(1.0, semantic))
    lexical = min(len(hits) / 3, 1.0)
    page_penalty = 0.12 if int(item['page_number']) == 1 else 0.0
    score = 0.60 * semantic + 0.40 * lexical - page_penalty
    if numerical_result_hint:
        score += 0.12
    # Show a window around a cue, not just the beginning of the chunk.
    match = numerical if numerical_result_hint else next(m for m in matches if m)
    start = max(0, match.start() - 100)
    end = min(len(text), match.end() + 210)
    snippet = ('...' if start else '') + text[start:end] + ('...' if end < len(text) else '')
    return {**item, 'section_signals': hits, 'numeric_result_hint': numerical_result_hint,
            'hybrid_score': round(score, 6), 'matched_excerpt': snippet}


def select(groups, paper_id, theme, usage):
    best = {}
    for group in groups:
        for item in group:
            if item['paper_id'] != paper_id:
                raise ValueError('Retrieved evidence belongs to a different paper')
            if not item.get('text', '').strip():
                continue
            eid = item['evidence_id']
            if eid not in best or float(item['similarity_score']) > float(best[eid]['similarity_score']):
                best[eid] = item
    pool = [scored for item in best.values() if (scored := inspect_candidate(item, theme)) is not None]
    selected, pages = [], set()
    while pool and len(selected) < KEEP:
        def priority(item):
            return (item['hybrid_score'] - 0.10 * usage[item['evidence_id']]
                    - (0.09 if item['page_number'] in pages else 0.0))
        winner = max(pool, key=priority)
        pool.remove(winner)
        selected.append(winner)
        pages.add(winner['page_number'])
        usage[winner['evidence_id']] += 1
    return selected, len(best)


def summarize(sections):
    counts = Counter(item['evidence_id'] for groups in sections.values() for group in groups for item in group['candidates'])
    items = [item for groups in sections.values() for group in groups for item in group['candidates']]
    total = len(items)
    return {'candidate_assignments': total, 'unique_passages': len(counts),
            'repeated_assignments': total - len(counts),
            'unique_ratio': round(len(counts)/total, 4) if total else 0,
            'page_one_assignments': sum(int(item['page_number']) == 1 for item in items),
            'performance_numeric_hint_count': sum(item['numeric_result_hint'] for item in items)}


def retrieve_sections(result):
    old = vector_store.COLLECTION_NAME
    vector_store.COLLECTION_NAME = result['index_info']['collection']
    sections = {}
    usage = Counter()
    try:
        # Prioritize scarce evidence themes before general methodology.
        for theme in ('limitations', 'performance', 'experimental_setup', 'methodology'):
            print('\n' + '=' * 64 + '\n' + theme.upper())
            sections[theme] = []
            for paper in result['selected_papers']:
                pid = paper['paper_id']
                print('\nPaper:', paper['title'])
                groups = [vector_store.retrieve_evidence(q, limit=POOL_SIZE, paper_id=pid)
                          for q in THEMES[theme]['queries']]
                chosen, pool_count = select(groups, pid, theme, usage)
                print('Distinct candidates inspected:', pool_count)
                for item in chosen:
                    print(f"  {item['evidence_id']} | Page {item['page_number']} | Semantic {item['similarity_score']:.4f} | Hybrid {item['hybrid_score']:.4f}")
                    print('  Signals:', ', '.join(item['section_signals']))
                    if item['numeric_result_hint']:
                        print('  Numeric result hint (requires verification)')
                    print('  ' + item['matched_excerpt'])
                if len(chosen) < KEEP:
                    print(f'  Evidence gap: {KEEP - len(chosen)} slot(s) unfilled; no more eligible candidates in pool.')
                sections[theme].append({'paper_id': pid, 'title': paper['title'], 'candidates': chosen,
                                        'pool_count': pool_count, 'unfilled_slots': KEEP - len(chosen)})
    finally:
        vector_store.COLLECTION_NAME = old
    return sections


def main():
    print('SCHOLARFLOW AI - HYBRID SECTION RETRIEVAL V2')
    session = (DATA_DIR / 'active_automated_session.txt').read_text(encoding='utf-8').strip()
    if not re.fullmatch(r'[a-f0-9]{32}', session):
        raise ValueError('Invalid session ID')
    source = DATA_DIR / 'automated_runs' / f'{session}.json'
    result = json.loads(source.read_text(encoding='utf-8'))
    if result.get('session_id') != session or not result.get('selected_papers') or not result.get('index_info', {}).get('collection'):
        raise ValueError('No completed research index for this session')
    print('Session:', session)
    print('Collection:', result['index_info']['collection'])
    started = perf_counter()
    sections = retrieve_sections(result)
    metrics = summarize(sections)
    print('\n' + '=' * 64 + '\nRETRIEVAL SUMMARY (unverified candidates)')
    for theme, groups in sections.items():
        print(f"{theme}: {sum(len(g['candidates']) for g in groups)} candidates | papers with candidates: {sum(bool(g['candidates']) for g in groups)}/{len(groups)}")
    for key, value in metrics.items():
        print(key.replace('_', ' ').title() + ':', value)
    previous = DATA_DIR / 'deep_retrieval' / f'{session}.json'
    baseline = None
    if previous.exists():
        old = json.loads(previous.read_text(encoding='utf-8'))
        if old.get('session_id') == session and old.get('collection') == result['index_info']['collection']:
            old_items = [item for groups in old['themes'].values() for g in groups for item in g['candidates']]
            baseline = {'candidate_assignments': len(old_items), 'unique_passages': len({i['evidence_id'] for i in old_items}),
                        'page_one_assignments': sum(int(i['page_number']) == 1 for i in old_items)}
            print('V1 baseline:', baseline)
    elapsed = round(perf_counter() - started, 2)
    print('Groq API requests: 0')
    print('Retrieval time:', elapsed, 'seconds')
    output = {'session_id': session, 'question': result['question'], 'collection': result['index_info']['collection'],
              'created_at': datetime.now(timezone.utc).isoformat(), 'status': 'unverified_candidates',
              'retrieval_version': 'hybrid_v2', 'themes': sections, **metrics, 'baseline_v1': baseline,
              'retrieval_seconds': elapsed}
    folder = DATA_DIR / 'deep_retrieval_v2'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{session}.json'
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding='utf-8')
    temp.replace(path)
    print('Saved to:', path)
    print('Original index, results, review and V1 evidence were not modified.')
    print('Section signals are heuristics; verify relevance and claim support before synthesis.')


if __name__ == '__main__':
    main()
