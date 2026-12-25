"""UNFROZEN CPU-only donor construction, not an allocated/final study.

Question: can task-conditioned computation transfer without a donor example
ever demonstrating the OLD/NEW answer difference? These data do not establish
that an activation contrast is semantically pure or that intervention works.
No model imports, fitted probes, correctness selection or target-answer inputs.
"""
from collections import Counter
from itertools import product
import numpy as np
import independent_operator_foundation_v83 as base
import task_contrast_curriculum_v102 as curriculum

SEED = 181208
LAYOUTS = ('original', 'facts_reordered', 'query_first')
TASKS = ('old_game', 'new_game')


def make_data():
    groups = {}
    for layout in LAYOUTS:
        groups['donor_'+layout] = [
            curriculum.row(base.scene(SEED, s, 'task_binding_donors_20261218'),
                           task, a, b, m, order, layout)
            for s, (a, b), m, order, task in product(
                range(4), ((0, 0), (0, 1), (1, 0)), range(4), range(2), TASKS)]
        groups['recipient_'+layout] = [
            r for s, a, b, m, order in product(range(2), range(2), range(2), range(4), range(2))
            for r in curriculum.quartet(
                base.scene(SEED, s, 'task_binding_recipients_20261218'), a, b, m, order, layout)]
    data = dict(seed=SEED, groups=groups, frozen=False, allocated=False,
                no_neural_outcomes=True, no_correctness_based_donor_selection=True,
                status='UNFROZEN data/prerequisite only; numerical convention, runtime and final estimands unresolved')
    validate(data)
    return data


def validate(data):
    groups = data['groups']
    assert set(groups) == {kind+'_'+layout for kind in ('donor', 'recipient') for layout in LAYOUTS}
    all_rows = [r for rows in groups.values() for r in rows]
    assert len({r['case_id'] for r in all_rows}) == len(all_rows)
    donor_scenes = {r['scene_unit'] for r in groups['donor_original']}
    recipient_scenes = {r['scene_unit'] for r in groups['recipient_original']}
    assert donor_scenes.isdisjoint(recipient_scenes)
    for layout in LAYOUTS:
        donors, recipients = groups['donor_'+layout], groups['recipient_'+layout]
        assert len(donors) == 192 and len(recipients) == 256
        assert all((r['a'], r['b']) != (1, 1) for r in donors)
        assert Counter((r['task'], r['d']) for r in donors) == {
            (task, answer):48 for task in TASKS for answer in (0, 1)}
        paired = {}
        for r in donors:
            key = tuple(r[k] for k in ('scene_unit', 'a', 'b', 'm', 'order'))
            paired.setdefault(key, {})[r['task']] = r
        assert len(paired) == 96
        for pair in paired.values():
            assert set(pair) == set(TASKS)
            assert pair['old_game']['d'] == pair['new_game']['d']
        assert Counter(r['task'] for r in recipients) == dict(world=128, old_game=64, new_game=64)
        assert Counter((r['task'], r['d']) for r in recipients) == {
            ('world', 0):64, ('world', 1):64, ('old_game', 0):32,
            ('old_game', 1):32, ('new_game', 0):32, ('new_game', 1):32}
    for r in all_rows:
        parity = (0, 1, 1, 0)[r['m']]
        expected = r['physical_state'] if r['task'] == 'world' else (
            parity if r['task'] == 'old_game' else parity ^ int(r['a'] == r['b'] == 1))
        assert r['d'] == expected and r['target'] == ('Closed', 'Open')[expected]
    return dict(passed=True, donor_rows=576, recipient_rows=768,
                donor_examples_with_different_OLD_NEW_answers=0,
                donor_answers_exactly_balanced_per_task=True,
                disjoint_scene_units=True, no_neural_calls=True,
                not_a_semantic_purity_or_no_answer_information_proof=True)


def paired_task_direction(rows, activations):
    """Equal-weight NEW-minus-OLD, using every donor and no recipient fields.

    Activation values are future measurements, not available neural evidence.
    The contrast can contain entangled nuisance information despite label
    balance; crossed donor-pool and intervention controls remain necessary.
    """
    x = np.asarray(activations, dtype=np.float64)
    assert x.ndim == 2 and x.shape[0] == len(rows) and np.isfinite(x).all()
    pairs = {}
    for index, r in enumerate(rows):
        assert r['task'] in TASKS and (r['a'], r['b']) != (1, 1)
        key = tuple(r[k] for k in ('scene_unit', 'a', 'b', 'm', 'order'))
        assert r['task'] not in pairs.setdefault(key, {})
        pairs[key][r['task']] = index
    assert len(pairs)*2 == len(rows) and all(set(p) == set(TASKS) for p in pairs.values())
    return np.mean([x[p['new_game']]-x[p['old_game']] for p in pairs.values()], axis=0)
