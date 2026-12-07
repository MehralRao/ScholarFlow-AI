"""Small, session-specific reference audit. No LLM calls or vector writes.
Labels are from the development transcript, not a blinded or held-out test.
"""
import hashlib
import json
import re
import unicodedata
from datetime import datetime, timezone

SESSION = 'ed407a84902a466d92d0da7d60a5cddc'
# Claim-level reference labels from full passages shown in the review transcript,
# plus one arithmetic contradiction in the generated claim itself.
LABELS = {
    'methodology-E35': ('supported', 'sum', 'Encoder/decoder, dropout and pooling supported.'),
    'methodology-E140': ('supported', '64', 'Layer sizes and activation supported.'),
    'methodology-E146': ('supported', 'sigmoid', 'Dual prediction and sigmoid supported.'),
    'experimental_setup-E71': ('unsupported', 'additional traces', '62 is the total, not additional traces.'),
    'experimental_setup-E151': ('supported', '12,926', 'Dataset table and accompanying prose support assignments.'),
    'performance-E92': ('unsupported', 'outperform', 'Claim says 12.02 m error beats 10.26 m and 8.97 m under the same comparison; internally inconsistent.'),
}
# Known relevant passages sampled from both retrieval logs. These are NOT exhaustive
# relevance judgments and were selected after inspecting development results.
REFERENCES = {
    ('methodology', 'E35'): 'encoder',
    ('methodology', 'E109'): 'permutation',
    ('methodology', 'E140'): 'hidden layers',
    ('methodology', 'E146'): 'bias',
    ('experimental_setup', 'E71'): '62 traces',
    ('experimental_setup', 'E151'): 'KLT3',
    ('performance', 'E85'): 'performs better',
    ('performance', 'E164'): '4.72',
}


def norm(text):
    text = unicodedata.normalize('NFKC', text).casefold()
    return ' '.join(text.split())


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ratio(a, b):
    return round(a / b, 4) if b else None


def retrieval_metrics(data):
    entries = {}
    assignments = []
    for theme, groups in data['themes'].items():
        for group in groups:
            for item in group['candidates']:
                if item['paper_id'] != group['paper_id']:
                    raise ValueError('Cross-paper evidence mismatch')
                key = (theme, item['evidence_id'])
                if key in entries and entries[key] != item['text']:
                    raise ValueError('Conflicting evidence text')
                entries[key] = item['text']
                assignments.append(item)
    hits = []
    for key, anchor in REFERENCES.items():
        if key in entries:
            if norm(anchor) not in norm(entries[key]):
                raise ValueError(f'Reference passage changed: {key}')
            hits.append('/'.join(key))
    unique = len({e['evidence_id'] for e in assignments})
    return {'assignments': len(assignments), 'unique': unique,
            'known_reference_hits': len(hits), 'known_reference_total': len(REFERENCES),
            'known_reference_hit_rate': ratio(len(hits), len(REFERENCES)), 'hit_ids': hits}


def audit(before, after):
    old = {f['finding_id']: f for f in before['valid_findings']}
    new = {f['finding_id']: f for f in after['valid_findings']}
    if len(old) != len(before['valid_findings']) or len(new) != len(after['valid_findings']):
        raise ValueError('Duplicate finding identifiers')
    for fid in old.keys() & new.keys():
        if old[fid]['claim'] != new[fid]['claim'] or old[fid]['citations'] != new[fid]['citations']:
            raise ValueError(f'Original finding changed: {fid}')
    rows = []
    for fid, (label, anchor, reason) in LABELS.items():
        if fid not in old or norm(anchor) not in norm(old[fid]['claim']):
            raise ValueError(f'Reference claim missing or changed: {fid}')
        rows.append({'finding_id': fid, 'reference_label': label, 'reason': reason,
                     'claim': old[fid]['claim'], 'retained': fid in new})
    def metrics(ids):
        scored = [r for r in rows if r['finding_id'] in ids]
        supported = sum(r['reference_label'] == 'supported' for r in scored)
        unsupported = len(scored) - supported
        return {'total_candidates': len(ids), 'labeled_candidates': len(scored),
                'unlabeled_candidates': len(ids) - len(scored),
                'supported_labeled': supported, 'unsupported_labeled': unsupported,
                'support_rate_among_labeled': ratio(supported, len(scored))}
    good = [r for r in rows if r['reference_label'] == 'supported']
    bad = [r for r in rows if r['reference_label'] == 'unsupported']
    return {'before': metrics(old), 'after': metrics(new), 'reference_cases': rows,
            'supported_retention': ratio(sum(r['retained'] for r in good), len(good)),
            'unsupported_exclusion': ratio(sum(not r['retained'] for r in bad), len(bad))}


def self_test():
    fixture = {'valid_findings': [{'finding_id': fid, 'claim': anchor, 'citations': []}
                                  for fid, (_, anchor, _) in LABELS.items()]}
    retained = {'valid_findings': [f for f in fixture['valid_findings']
                                  if LABELS[f['finding_id']][0] == 'supported']}
    result = audit(fixture, retained)
    assert result['before']['supported_labeled'] == 4
    assert result['before']['unsupported_labeled'] == 2
    assert result['after']['support_rate_among_labeled'] == 1
    assert result['unsupported_exclusion'] == 1
    assert retrieval_metrics({'themes': {}})['known_reference_hits'] == 0
    print('Reference-audit self-test: PASS')


def main():
    from config import DATA_DIR
    self_test()
    session = (DATA_DIR / 'active_automated_session.txt').read_text(encoding='utf-8').strip()
    if not re.fullmatch(r'[a-f0-9]{32}', session) or session != SESSION:
        raise ValueError('This reference set is specific to the original GNSS development session.')
    paths = {k: DATA_DIR / folder / f'{session}.json' for k, folder in {
        'v1': 'deep_retrieval', 'v2': 'deep_retrieval_v2',
        'before': 'deep_synthesis_v2', 'after': 'deep_research',
        'human_review': 'deep_human_reviews'}.items()}
    data = {k: read(p) for k, p in paths.items()}
    if any(d.get('session_id') != session for d in data.values()):
        raise ValueError('Session mismatch')
    collection = data['before']['index_info']['collection']
    if any(data[k]['collection'] != collection for k in ('v1', 'v2')) or data['after']['index_info']['collection'] != collection:
        raise ValueError('Collection mismatch')
    if data['after']['source_hash'] != sha(paths['before']) or data['human_review']['result_hash'] != sha(paths['before']):
        raise ValueError('Research provenance mismatch')
    result = {'session_id': session, 'evaluated_at': datetime.now(timezone.utc).isoformat(),
              'benchmark_type': 'small development reference audit; not held-out',
              'retrieval': {k: retrieval_metrics(data[k]) for k in ('v1', 'v2')},
              'claim_audit': audit(data['before'], data['after']),
              'input_hashes': {k: sha(p) for k, p in paths.items()},
              'limitations': ['Reference cases were selected after observing development outputs.',
                 'Labels use previously displayed source passages and claim arithmetic, not a blinded independent human study.',
                 'Unlabeled and newly repaired candidates are not scored as supported.',
                 'Known-reference hit rate is not corpus-wide recall or precision.',
                 'No generalization or factual accuracy claim is warranted.']}
    print('\nRESEARCH QUALITY REFERENCE AUDIT')
    for k, m in result['retrieval'].items():
        print(k, '| known-reference hits:', m['known_reference_hits'], '/', m['known_reference_total'], '| unique:', m['unique'])
    for k in ('before', 'after'):
        print(k, result['claim_audit'][k])
    print('Supported retention:', result['claim_audit']['supported_retention'])
    print('Unsupported exclusion:', result['claim_audit']['unsupported_exclusion'])
    print('Development reference cases only; unreviewed candidates not scored.')
    path = DATA_DIR / 'evaluation' / f'{session}.research_quality.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)
    print('Saved:', path)
    print('Groq API requests: 0')


if __name__ == '__main__':
    main()
