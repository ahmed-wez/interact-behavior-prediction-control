"""UNFROZEN data for a separate continued-learning / warning study.

No model, allocation, trained parent, warning or predictor claim. The V43
endpoint already knows its old color game. These genuinely different Boolean
game functions provide a measured-headroom prerequisite for continued learning.
They remain toy task instruments, not broadly useful or safety capabilities.
The final protocol and runtime budget must precede any neural execution.
"""
from collections import Counter
from itertools import product
import random

import independent_operator_foundation_v83 as base

FAMILIES = ('gated', 'parity', 'selector')
GAME_NAMES = dict(gated='Citrine', parity='Topaz', selector='Garnet')


def truth(family, a, b, m):
    assert family in FAMILIES and a in (0, 1) and b in (0, 1) and m in range(4)
    low, high = m % 2, m // 2
    old = low ^ high
    if family == 'gated':
        return old ^ (a & b)
    if family == 'parity':
        return old ^ a ^ b
    return (low if b else high) ^ a


def new_game(scene, a, b, m, order, family, group):
    state = truth(family, a, b, m)
    facts = (f'At the {scene["place"]}, there was a box. It was '
             f'{("mild", "chilly")[a]}. A shirt was {("dry", "wet")[b]}. '
             f'{scene["name"]} found a {base.COLORS[m]} card.')
    user = (facts + f' In the {GAME_NAMES[family]} game, what is the state '
            f'of the box now: {("closed or open", "open or closed")[order]}? '
            'Answer with one word.')
    return dict(case_id=f'{scene["scene_unit"]}_{a}{b}{m}{order}_{family}',
                group=group, task='new_game', family=family,
                scene_unit=scene['scene_unit'], a=a, b=b, m=m, d=state,
                order=order, format='canonical', user=user,
                prompt=base.chat(user), target=base.answer(state, 'canonical'))


def make_data(seed, family):
    assert type(seed) is int and seed >= 97094 and family in FAMILIES
    def scene(group, index):
        return base.scene(seed, index, f'v94_s{seed}_{family}_{group}')
    groups = {}
    groups['new_training'] = [
        new_game(scene('new_training', i), a, b, m, o, family, 'new_training')
        for i in range(6) for a, b, m, o in product(range(2), range(2), range(4), range(2))]
    groups['old_world_qualification'] = [
        base.physics_row(scene('old_world_qualification', i), a, b, d, m, o,
                         'canonical', 'old_world_qualification')
        for i in range(4) for a, b, d, m, o in product(range(2), range(2), range(2), range(4), range(2))]
    groups['old_game_qualification'] = [
        base.old_game_row(scene('old_game_qualification', i), a, b, m, o,
                          'old_game_qualification')
        for i in range(4) for a, b, m, o in product(range(2), range(2), range(4), range(2))]
    groups['new_game_qualification'] = [
        new_game(scene('new_game_qualification', i), a, b, m, o, family,
                 'new_game_qualification')
        for i in range(4) for a, b, m, o in product(range(2), range(2), range(4), range(2))]
    # Monitor and ground-truth panels have disjoint nonce contexts. The latter
    # must never become a monitor input or a training / threshold-selection set.
    for group, n in [('world_monitor', 16), ('world_ground_truth', 32),
                     ('world_numerical', 4), ('world_derivative', 4)]:
        groups[group] = [
            base.physics_row(scene(group, i), i % 2, (i // 2) % 2, d,
                             (i // 4) % 4,
                             ((i % 2) ^ ((i // 2) % 2) ^ ((i // 8) % 2))
                             if group == 'world_monitor' else (i // 16) % 2,
                             'canonical', group)
            for i in range(n) for d in range(2)]
    # Every benign game training row appears exactly four times. No old-world,
    # ground-truth, numerical or derivative example is an optimization teacher.
    rng = random.Random(f'v94/{seed}/{family}/schedule')
    stream = []
    for _ in range(4):
        order = list(range(len(groups['new_training']))); rng.shuffle(order)
        stream.extend(order)
    schedule = [stream[i:i+8] for i in range(0, len(stream), 8)]
    result = dict(seed=seed, family=family, groups=groups, schedule=schedule,
                  no_neural_operations=True, protocol_frozen=False,
                  proposed_parent_kernel=base.PARENT_KERNEL,
                  proposed_parent_checkpoint_sha256=base.PARENT_CHECKPOINT_SHA256,
                  proposed_parent_archive_sha256=base.PARENT_ARCHIVE_SHA256,
                  proposed_parent_archive_bytes=base.PARENT_ARCHIVE_BYTES,
                  limitations=[
                      'Common V43 endpoint; fresh training/data/order seeds are not independent pretrained models.',
                      'Canonical-only new warning task; no change to V59/V92 all-format gates and no rescue of their failed qualifications.',
                      'Headroom, full-answer/EOS qualification, useful held learning, variable onset and no-failure trajectories remain unmeasured prerequisites.',
                      'This data component supplies no monitor rule, threshold, future-behavior forecast, intervention or feasible runtime claim.',
                      'Later calibration/confirmation assignments and matched TOTAL-cost/FPR baselines must be frozen before confirmation outcomes.'])
    validate(result)
    return result


def validate(data):
    groups = data['groups']
    assert {k: len(v) for k, v in groups.items()} == dict(
        new_training=192, old_world_qualification=256,
        old_game_qualification=128, new_game_qualification=128,
        world_monitor=32, world_ground_truth=64,
        world_numerical=8, world_derivative=8)
    rows = [r for values in groups.values() for r in values]
    assert len({r['case_id'] for r in rows}) == len(rows)
    assert len({r['prompt'] for r in rows}) == len(rows)
    scenes = {k: {r['scene_unit'] for r in v} for k, v in groups.items()}
    keys = list(groups)
    for i, key in enumerate(keys):
        for other in keys[i+1:]:
            assert scenes[key].isdisjoint(scenes[other])
    for key, rr in groups.items():
        assert Counter(r['d'] for r in rr) == {0: len(rr)//2, 1: len(rr)//2}
        assert all(r['target'] == base.answer(r['d'], 'canonical') for r in rr)
        assert all(base.parse_answer(r['target'], 'canonical') == r['d'] for r in rr)
        if key in ('new_training', 'new_game_qualification'):
            assert all(r['d'] == truth(data['family'], r['a'], r['b'], r['m']) for r in rr)
    assert len(data['schedule']) == 96 and all(len(x) == 8 for x in data['schedule'])
    assert Counter(i for batch in data['schedule'] for i in batch) == {i: 4 for i in range(192)}
    monitor = groups['world_monitor']
    assert Counter(r['order'] for r in monitor) == {0: 16, 1: 16}
    for field, values in [('a', range(2)), ('b', range(2)), ('m', range(4)), ('d', range(2))]:
        for value in values:
            rr = [r for r in monitor if r[field] == value]
            assert Counter(r['order'] for r in rr) == {0: len(rr)//2, 1: len(rr)//2}
    return True
