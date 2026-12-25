"""Recompute the report's public token comparisons and finite-panel summaries."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT / 'results' / name).read_bytes())


def reproduce():
    forecasts = read('v105_complete_sequences.json')
    calculated = {}
    for case in forecasts['records']:
        for method, tokens in case['forecasts'].items():
            count = calculated.setdefault(method, dict(n=0, exact=0, first_token=0))
            count['n'] += 1
            count['exact'] += tokens == case['actual']
            count['first_token'] += tokens[:1] == case['actual'][:1]
    assert calculated == forecasts['totals']
    decoded = read('v110_decoding.json')['selected_case_flags']
    decoding = dict(n=len(decoded), all_bits=sum(all(r['bit_correct']) for r in decoded),
                    actual_correct=sum(r['actual_complete_correct'] for r in decoded),
                    direct_probe_correct=sum(r['direct_correct'] for r in decoded))
    ordering = read('v110_marker_ordering.json')['points']
    bad = [r for r in ordering if r['layout'] == 'query_first']
    paired = read('matched_training_order.json')
    return dict(
        neural_models_loaded=0, model_calls=0, V105=calculated,
        V105_family_status=forecasts['family_status'], V110_decoding=decoding,
        reversed_conflict_pairs=sum(r['margin_difference'] < 0 for r in bad),
        conflict_pairs=len(bad),
        acquisition=read('citrine_acquisition.json')['arms'],
        curriculum_gates=read('curriculum_acquisition.json')['arm']['gates'],
        matched_order=paired['arms'],
        extra_shuffled_retention_regressions=paired['arms']['shuffled']['regressions'] - paired['arms']['curriculum']['regressions'],
        scope='CPU recomputation of reviewed exports. No new neural replication, changed parser or successful prevention claim.',
    )


if __name__ == '__main__':
    result = reproduce()
    path = ROOT / 'results/reproduced_summary.json'
    path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(
        V105_cubic_exact=result['V105']['cubic']['exact'],
        V110_decoding=result['V110_decoding'],
        reversed_pairs=result['reversed_conflict_pairs'],
        extra_shuffled_regressions=result['extra_shuffled_retention_regressions'],
        neural_models_loaded=0), indent=2))
