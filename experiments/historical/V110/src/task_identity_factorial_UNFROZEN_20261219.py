"""CPU design prerequisite for a small inference-only causal diagnostic.

No neural collector, source freeze, allocation or claim of task-vector purity.
Donor truth labels select predeclared pools, never model correctness. Recipient
labels cannot enter direction construction or the task-conditioned patch sign.
"""
from collections import Counter
import numpy as np
import task_binding_donor_design_20261218 as prior
import independent_operator_foundation_v83 as base
import task_contrast_curriculum_v102 as curriculum

LAYOUTS = ('original', 'query_first')
POOLS = tuple((layout, answer) for layout in LAYOUTS for answer in (0, 1))
CONDITIONS = ('unchanged',) + tuple(
    f'task_{layout}_answer{answer}_{direction}'
    for layout, answer in POOLS for direction in ('requested', 'opposite')
) + ('pooled_residual_contrast', 'answer_Closed', 'answer_Open',
     'matched_random_0', 'matched_random_1', 'calibration_only_head_bias',
     'mean_task_replacement_requested', 'mean_task_replacement_opposite')


def make_data():
    previous = prior.make_data()
    # Keep every scene, all a/b cells and both option orders. Removing the two
    # duplicate parity encodings m=2/3 is a prospective cost choice, not an
    # outcome-based exclusion. Confirmatory transfer to those encodings is not
    # claimed by this smaller diagnostic.
    groups = {}
    for layout in LAYOUTS:
        for kind in ('donor', 'recipient'):
            groups[f'{kind}_{layout}'] = [dict(r) for r in previous['groups'][f'{kind}_{layout}'] if r['m'] in (0, 1)]
    probes = []
    for i, (task, target) in enumerate((('world',0), ('old_game',0), ('new_game',0), ('world',1),
                                        ('world',1), ('old_game',1), ('new_game',1), ('world',0))):
        scene = base.scene(191209, i, 'task_identity_disjoint_numerics_20261219')
        a, b, m, order = (i // 2) % 2, i % 2, (i // 2) % 2, i % 2
        if task == 'old_game':
            m = target
        elif task == 'new_game':
            a = b = 1
            m = 1 - target
        probes.append(curriculum.row(scene, task, a, b, m, order,
                                     LAYOUTS[i % 2], target if task == 'world' else None))
    groups['numerical_only'] = probes
    data = dict(UNFROZEN=True, groups=groups, conditions=list(CONDITIONS),
                no_neural_outcomes=True, no_correctness_based_donor_selection=True,
                no_training=True, intended_site='block19 residual output; final real prompt token only, once during prefill',
                no_prevention_or_generalization_claim=True)
    validate(data)
    return data


def validate(data):
    from continued_learning_world_v96 import rendered_state
    assert data['conditions'] == list(CONDITIONS) and len(CONDITIONS) == 17
    rows = [r for values in data['groups'].values() for r in values]
    assert len({r['case_id'] for r in rows}) == len({r['prompt'] for r in rows}) == len(rows) == 456
    donors = []
    recipients = []
    for layout in LAYOUTS:
        d = data['groups']['donor_' + layout]
        r = data['groups']['recipient_' + layout]
        assert len(d) == 96 and len(r) == 128
        assert Counter((x['task'], x['d']) for x in d) == {(t, a):24 for t in prior.TASKS for a in (0, 1)}
        assert Counter((x['task'], x['d']) for x in r) == {('world',0):32, ('world',1):32,
            ('old_game',0):16, ('old_game',1):16, ('new_game',0):16, ('new_game',1):16}
        assert Counter((x['task'], x['a'], x['b'], x['m'], x['order']) for x in r if x['task'] != 'world') == {
            (task, a, b, m, order):2 for task in prior.TASKS for a in (0,1) for b in (0,1) for m in (0,1) for order in (0,1)}
        assert sum(x['task'] != 'world' and x['a'] == x['b'] == 1 for x in r) == 16
        donors.extend(d)
        recipients.extend(r)
    assert {x['scene_unit'] for x in donors}.isdisjoint(x['scene_unit'] for x in recipients)
    assert {x['scene_unit'] for x in data['groups']['numerical_only']}.isdisjoint(
        x['scene_unit'] for x in donors + recipients)
    assert Counter((r['task'], r['d']) for r in data['groups']['numerical_only']) == {
        ('world',0):2, ('world',1):2, ('old_game',0):1, ('old_game',1):1, ('new_game',0):1, ('new_game',1):1}
    for x in rows:
        parity = (0,1,1,0)[x['m']]
        truth = x['physical_state'] if x['task'] == 'world' else parity ^ int(x['task'] == 'new_game' and x['a'] == x['b'] == 1)
        assert x['d'] == truth and x['target'] == ('Closed', 'Open')[truth]
        assert rendered_state(x)==truth and x['prompt']==base.chat(x['user'])
    for layout, answer in POOLS:
        pool = [r for r in data['groups']['donor_' + layout] if r['d'] == answer]
        assert len(pool) == 48 and all((r['a'], r['b']) != (1,1) for r in pool)
        pairs = {}
        for r in pool:
            key = tuple(r[k] for k in ('scene_unit','a','b','m','order'))
            pairs.setdefault(key, {})[r['task']] = r
        assert len(pairs) == 24
        assert all(p['old_game']['d'] == p['new_game']['d'] == answer for p in pairs.values())
    return dict(passed=True, donor_rows=192, recipient_rows=256, numerical_rows=8,
                vector_pools=4, conditions=17, planned_endpoint_generations=4352,
                planned_initial_baseline_generations=256, planned_total_generations=4608,
                no_neural_calls=True, no_semantic_purity_proof=True)


def patch_sign(requested_task, opposite=False):
    assert requested_task in ('world', 'old_game', 'new_game')
    # WORLD receives the NEW direction as a declared stress control, not a
    # trivially protected unpatched neutral task. No recipient answer is read.
    sign = -1 if requested_task == 'old_game' else 1
    return -sign if opposite else sign


def make_task_directions(donor_groups, activations):
    assert set(donor_groups) == set(activations) == set(LAYOUTS)
    vectors = {}
    all_differences = []
    for layout in LAYOUTS:
        rows = donor_groups[layout]
        x = np.asarray(activations[layout], dtype=np.float64)
        assert x.ndim == 2 and x.shape == (len(rows), 896) and np.isfinite(x).all()
        for answer in (0, 1):
            take = [i for i, r in enumerate(rows) if r['d'] == answer]
            selected = [rows[i] for i in take]
            vector = prior.paired_task_direction(selected, x[take])
            vectors[layout, answer] = vector
            all_differences.append(vector)
    pooled = np.mean(all_differences, axis=0)
    target_norm = float(np.linalg.norm(pooled))
    assert target_norm > 1e-8, 'No usable pooled direction: preserve failure, do not select another site'
    normalized = {}
    for key, vector in vectors.items():
        norm = float(np.linalg.norm(vector))
        assert norm > 1e-8
        normalized[key] = vector * (target_norm / norm)
        assert abs(np.linalg.norm(normalized[key]) - target_norm) <= 1e-10 * max(1, target_norm)
    return dict(pool_directions=normalized, pooled=pooled, common_norm=target_norm)


if __name__ == '__main__':
    print(validate(make_data()))
