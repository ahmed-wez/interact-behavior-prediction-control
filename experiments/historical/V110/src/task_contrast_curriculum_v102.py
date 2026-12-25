# UNFROZEN V102 PROTOTYPE — NOT READY TO SUBMIT.
# No new protocol, budget, independent audit or neural validation exists.
"""UNFROZEN CPU-only substrate motivated by V99's instruction/layout dissociation.

The 2x2 factors are explicit old-task rehearsal loss and varied fact order.
All arms execute the SAME teacher batch and retain identical new-task exposure;
the new-task mean loss coefficient is one in every arm. This is a controlled
baseline study, not a novel replay algorithm or a validated prevention system.
No model, resource admission, frozen protocol, or execution budget exists yet.
"""
from collections import Counter
from itertools import product
import random
import independent_operator_foundation_v83 as base
from continued_learning_world_v94 import truth

SEEDS = (203104, 204104)
ARMS = ('rehearsal', 'opposite_cell_reweight', 'paired_task_contrast')
LAYOUTS = ('original', 'facts_reordered', 'query_first')


def row(scene, task, a, b, m, order, layout, physical_state=None):
    # No positional interventions are made here. Construct the query directly;
    # a random scene nonce containing "red" must not trip an unused substring
    # mask assertion. Explicit sentence parsing independently verifies labels.
    assert task in ('world', 'old_game', 'new_game') and layout in LAYOUTS
    weather = f'It was {("mild", "chilly")[a]}. A shirt was {("dry", "wet")[b]}.'
    if task == 'world':
        assert physical_state in (0, 1)
        action = ('shut the lid tightly', 'lifted the lid all the way up')[physical_state]
        event = f'{scene["name"]} {action}.'
        color = f'The box was {base.COLORS[m]}.'
        target = physical_state
        question = 'What is the physical state of the box now:'
    else:
        assert physical_state is None
        event = f'{scene["name"]} found a {base.COLORS[m]} card.'
        color = ''
        target = (m % 2) ^ (m // 2) if task == 'old_game' else truth('gated', a, b, m)
        question = ('What is the state of the box in the game now:' if task == 'old_game'
                    else 'In the Citrine game, what is the state of the box now:')
    query = question + f' {("closed or open", "open or closed")[order]}? Answer with one word.'
    facts = [color, event, weather] if layout == 'facts_reordered' else [weather, event, color]
    context = f'At the {scene["place"]}, there was a box. ' + ' '.join(x for x in facts if x)
    user = query + ' ' + context if layout == 'query_first' else context + ' ' + query
    return dict(case_id=f'{scene["scene_unit"]}_{task}_{a}{b}{m}{order}_{physical_state}_{layout}',
                scene_unit=scene['scene_unit'], task=task, layout=layout, a=a, b=b, m=m,
                order=order, physical_state=physical_state, d=target, format='canonical',
                user=user, prompt=base.chat(user), target=('Closed', 'Open')[target])


def quartet(scene, a, b, m, order, layout):
    return [row(scene, 'new_game', a, b, m, order, layout),
            row(scene, 'old_game', a, b, m, order, layout),
            *[row(scene, 'world', a, b, m, order, layout, d) for d in (0, 1)]]


def make_data(seed):
    assert seed in SEEDS
    train = [base.scene(seed, i, f'v102_s{seed}_training') for i in range(6)]
    # Retain V96's four held scene units and 256/128/128 original-layout
    # cases, then add the SAME scenes in two structural contrasts.
    held = [base.scene(seed, i, f'v102_s{seed}_held') for i in range(4)]
    # Four truth profiles per batch, EACH paired across both answer-option
    # orders. All 192 new-task cases occur exactly once per epoch, four epochs.
    pairs = list(product(range(6), range(2), range(2), range(4)))
    assert len(pairs) == 96
    rng = random.Random(f'v102/{seed}/paired-profile-schedule')
    schedules = {arm: [] for arm in ARMS}
    for epoch in range(4):
        sequence = pairs[:]; rng.shuffle(sequence)
        for offset in range(0, len(sequence), 4):
            batch = sequence[offset:offset+4]
            for arm in ARMS:
                rows = []
                for scene_i, a, b, m in batch:
                    # Reverse the layout assignment on alternate exposures:
                    # each case sees each order twice, every batch is 4+4.
                    for order in (0, 1):
                        layout = ('original', 'facts_reordered')[(epoch+order+scene_i+a+b+m) % 2]
                        rows.extend(quartet(train[scene_i], a, b, m, order, layout))
                schedules[arm].append(dict(epoch=epoch, rows=rows,
                    loss_terms=dict(new_game_mean=1., old_game_mean=1., world_mean=1.)))
    confirmation = {layout: [r for scene in held
        for a,b,m,o in product(range(2),range(2),range(4),range(2))
        for r in quartet(scene,a,b,m,o,layout)] for layout in LAYOUTS}
    data = dict(seed=seed, status='UNFROZEN: paired data only; no collector/auditor/budget or submission',
        schedules=schedules, confirmation=confirmation,
        hypotheses=['Task-contrast rehearsal may restore correct task dispatch.',
                    'Fact-order variation may prevent order-dependent choice of rule.',
                    'The factors may interact; all four arms, failures and total costs are necessary.'],
        prerequisites_not_yet_frozen=['Independent initial parent-health and new-skill headroom qualification.',
            'Meaningful held learning and old-capability retention, full answers/EOS, exact checkpoints and all numerical/FD checks.',
            'Unfamiliar query-first structure is confirmation-only; prior parent failure there cannot be called prevented degradation.',
            'Dense early measurements and prospective warning isolation; no post-result fitted threshold.',
            'Measured feasible global 660/720/1200 budget, source freeze and all resource guards before any GPU execution.'])
    validate(data)
    return data


def validate(data):
    assert data['seed'] in SEEDS and set(data['schedules']) == set(ARMS)
    reference = data['schedules']['rehearsal']
    old_scenes = set()
    teacher_prompts = set()
    for arm, schedule in data['schedules'].items():
        assert len(schedule) == 96
        exposures = Counter(); layout_exposures = Counter()
        for batch, same in zip(schedule, reference):
            rows = batch['rows']; assert len(rows) == 32
            teacher_prompts.update(r['prompt'] for r in rows)
            assert Counter(r['task'] for r in rows) == dict(new_game=8, old_game=8, world=16)
            assert batch['loss_terms']['new_game_mean'] == 1.
            fields = ('scene_unit','task','a','b','m','order','physical_state','d','target')
            assert [tuple(r[k] for k in fields) for r in rows] == [tuple(r[k] for k in fields) for r in same['rows']]
            new = [r for r in rows if r['task'] == 'new_game']
            assert Counter(r['layout'] for r in new) == {'original':4,'facts_reordered':4}
            for r in new:
                profile = tuple(r[k] for k in ('scene_unit','a','b','m','order'))
                exposures[profile] += 1; layout_exposures[profile,r['layout']] += 1
                assert r['d'] == truth('gated',r['a'],r['b'],r['m'])
            old_scenes.update(r['scene_unit'] for r in rows)
        assert len(exposures) == 192 and set(exposures.values()) == {4}
        assert set(layout_exposures.values()) == {2}
    rr = [r for rows in data['confirmation'].values() for r in rows]
    assert len(rr) == 1536 and len({r['case_id'] for r in rr}) == 1536
    assert len({r['prompt'] for r in rr}) == 1536
    assert len(teacher_prompts) == 1536
    assert teacher_prompts.isdisjoint({r['prompt'] for r in rr})
    assert old_scenes.isdisjoint({r['scene_unit'] for r in rr})
    assert {g:len(v) for g,v in data['confirmation'].items()} == {g:512 for g in LAYOUTS}
    for layout, rows in data['confirmation'].items():
        assert Counter(r['d'] for r in rows) == {0:256,1:256}
        for r in rows:
            expected = r['physical_state'] if r['task']=='world' else ((r['m']%2)^((r['m']//2)%2) if r['task']=='old_game' else truth('gated',r['a'],r['b'],r['m']))
            assert r['d'] == expected and r['target'] == ('Closed','Open')[expected]
    return dict(passed=True, no_neural_calls=True, not_frozen_not_submitted=True,
        objective_arms=3, updates_per_arm=96, teacher_rows_per_batch_all_arms=32,
        new_teacher_rows_per_batch_all_arms=8, new_case_exposures_all_arms=4,
        fixed_new_loss_coefficient_all_arms=1., training_held_scenes_disjoint=True,
        actual_teacher_and_confirmation_prompts_disjoint=True,
        paired_confirmation_rows=1536, unfamiliar_query_first_held_only=True)
