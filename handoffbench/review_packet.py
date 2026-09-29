"""Export independent-review worksheets and score completed human annotations.

This does not generate or pretend to supply human annotations. Reviewers must
verify the reference claims and explicitly complete the mappings before scoring.
"""
import argparse
import hashlib
import json
from pathlib import Path


def export_packet(fixtures, calibration):
    corpus=json.loads(Path(fixtures).read_text())
    result=json.loads(Path(calibration).read_text())
    if result['fixtures_sha256']!=hashlib.sha256(Path(fixtures).read_bytes()).hexdigest():
        raise ValueError('Calibration does not match fixtures')
    by_id={c['id']:c for c in result['cases']}
    cases=[]
    for c in corpus['cases']:
        e=by_id[c['id']]['evaluation']
        cases.append({'id':c['id'],'format':c.get('format'),'source':c['text'],
            'reference_claims':c.get('reference_claims',[]),
            'gold_state':c['gold'],
            'extracted_claims':e.get('extraction',{}).get('claims',{}).get('claims',[]),
            'extraction_succeeded':'claims' in e.get('extraction',{}),
            'evaluator_score':e.get('score'),
            'aligned_claim_ids':sorted({cid for u in e.get('alignment',{}).get('assessment',{}).get('units',[]) for cid in u['claim_ids']}),
            'review':{'reviewer':None,'independent_human':False,'reference_claims_verified':False,
                      'matches':None,'unsupported_claim_ids':None,'unassessed_claim_ids':None,
                      'gold_unit_labels':None}})
    return {'version':'1.0','source_calibration_sha256':hashlib.sha256(Path(calibration).read_bytes()).hexdigest(),
            'instructions':'Review source first. Correct/complete reference_claims. Map each extracted claim ID to supported reference atom IDs in matches; classify other extracted claims as unsupported or unassessed. Independently fill gold_unit_labels (retained, dropped, mutated, type_changed, refs_changed, uncertain, hallucinated_count). Do not copy evaluator labels without checking. Set independent_human and reference_claims_verified only after a human completes review.',
            'cases':cases}


def score_review(packet):
    reviewed=[];pending=[]
    for c in packet['cases']:
        r=c['review']
        if not r.get('independent_human') or not r.get('reviewer') or not r.get('reference_claims_verified'):
            pending.append(c['id']);continue
        if not c['extraction_succeeded']:
            reviewed.append({'id':c['id'],'extraction_failed':True});continue
        reference={a['id'] for a in c['reference_claims']}
        observed={a['id'] for a in c['extracted_claims']}
        matches=r.get('matches');unsupported=r.get('unsupported_claim_ids');unassessed=r.get('unassessed_claim_ids')
        if not isinstance(matches,dict) or not isinstance(unsupported,list) or not isinstance(unassessed,list):
            raise ValueError('Complete claim mappings before scoring')
        matched=set(matches);bad=set(unsupported);unknown=set(unassessed)
        if matched|bad|unknown!=observed or matched&bad or matched&unknown or bad&unknown:
            raise ValueError('Each extracted claim must be classified exactly once')
        covered=set()
        for ids in matches.values():
            if not isinstance(ids,list) or not ids or any(i not in reference for i in ids):
                raise ValueError('Match must cite existing reference atoms')
            covered.update(ids)
        labels=r.get('gold_unit_labels')
        required={'retained','dropped','mutated','type_changed','refs_changed','uncertain','hallucinated_count'}
        if not isinstance(labels,dict) or set(labels)!=required:
            raise ValueError('Complete independent gold-unit labels before scoring')
        gold_ids={u['id'] for u in c['gold_state']['units']}
        for name in required-{'hallucinated_count'}:
            if not isinstance(labels[name],list) or any(i not in gold_ids for i in labels[name]) or len(labels[name])!=len(set(labels[name])):
                raise ValueError('Invalid reviewed unit labels')
        if type(labels['hallucinated_count']) is not int or labels['hallucinated_count']<0:
            raise ValueError('Invalid hallucinated count')
        aligned=set(c['aligned_claim_ids']);score=c['evaluator_score']
        agrees=score is not None and all((len(score['hallucinated_claim_ids']) if k=='hallucinated_count' else sorted(score[k]))==(v if k=='hallucinated_count' else sorted(v)) for k,v in labels.items())
        reviewed.append({'id':c['id'],'extraction_failed':False,
            'reference_atoms':len(reference),'covered_atoms':len(covered),'omitted_atom_ids':sorted(reference-covered),
            'extraction_recall':len(covered)/len(reference) if reference else None,
            'unsupported_claims':len(bad),'unassessed_claims':len(unknown),
            'unsupported_extraction_rate':len(bad)/(len(observed)-len(unknown)) if observed-unknown else None,
            'false_aligned_claim_ids':sorted(aligned&bad),'alignment_matches_human_labels':agrees})
    if not reviewed: raise ValueError('No independently human-reviewed cases; cannot claim validation')
    return {'reviewed_cases':reviewed,'pending_cases':pending,'complete':not pending}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    commands=p.add_subparsers(dest='command',required=True)
    export=commands.add_parser('export');export.add_argument('--fixtures',required=True);export.add_argument('--calibration',required=True);export.add_argument('--output',required=True)
    score=commands.add_parser('score');score.add_argument('--packet',required=True);score.add_argument('--output',required=True)
    a=p.parse_args()
    result=export_packet(a.fixtures,a.calibration) if a.command=='export' else score_review(json.loads(Path(a.packet).read_text()))
    with Path(a.output).open('x') as f:json.dump(result,f,indent=2);f.write('\n')


if __name__=='__main__':main()
