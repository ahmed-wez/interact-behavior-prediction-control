"""Pure-array controls fitted only to declared donor data, never recipients."""
import numpy as np
import task_identity_factorial_UNFROZEN_20261219 as design


def same_norm(vector, norm):
    v = np.asarray(vector, dtype=np.float64)
    assert v.shape == (896,) and np.isfinite(v).all() and norm > 1e-8
    length = float(np.linalg.norm(v))
    assert length > 1e-8, 'Degenerate donor control: do not search another site'
    return v * (norm / length)


def fit_head_bias(logits, labels):
    """Exact calibration-set full-vocabulary argmax accuracy threshold search.

    Closed += b/2, Open -= b/2, every other coordinate unchanged. All possible
    winning-token transitions are enumerated; ties use actual vocabulary IDs.
    Select highest donor accuracy, then least |b|, then smaller b. No held data.
    """
    z = np.asarray(logits)
    labels = np.asarray(labels, dtype=np.int64)
    assert z.ndim == 2 and z.shape[1] == 151936 and z.shape[0] == len(labels) > 0
    assert np.isfinite(z).all() and set(labels.tolist()) <= {26884, 5002}
    c = z[:, 26884].astype(np.float64)
    o = z[:, 5002].astype(np.float64)
    other = z.copy()
    other[:, [26884, 5002]] = -np.inf
    other_id = other.argmax(1)
    other_value = other[np.arange(len(z)), other_id].astype(np.float64)
    breaks = sorted(set(np.concatenate((o-c, 2*(other_value-c), 2*(o-other_value))).tolist()))
    assert all(np.isfinite(breaks))
    candidates = set(breaks + [0., breaks[0]-1., breaks[-1]+1.])
    candidates.update((a+b)/2 for a, b in zip(breaks[:-1], breaks[1:]))
    ids = np.column_stack((np.full(len(z),26884), np.full(len(z),5002), other_id))
    scored = []
    for bias in sorted(candidates):
        values = np.column_stack((c+bias/2, o-bias/2, other_value))
        ties = values == values.max(1)[:, None]
        predicted = np.where(ties, ids, 151936).min(1)
        correct = int(np.sum(predicted == labels))
        scored.append((correct, float(bias)))
    correct, bias = min(scored, key=lambda row: (-row[0], abs(row[1]), row[1]))
    return dict(bias=bias, correct=correct, n=len(z), candidates=len(candidates),
                calibrated_on_donors_only=True, objective='full-vocabulary first-token accuracy',
                tie_rule='best accuracy; least absolute bias; then smaller bias; argmax uses lowest vocabulary ID',
                candidate_token_comparisons=len(candidates)*len(z)*3)


def make_bundle(donor_groups, activations, logits):
    canonical = design.make_data()
    assert set(donor_groups) == set(activations) == set(logits) == set(design.LAYOUTS)
    for layout in design.LAYOUTS:
        assert donor_groups[layout] == canonical['groups']['donor_'+layout], 'Only exact donor rows may fit controls'
        assert np.asarray(activations[layout]).shape == (96,896)
        assert np.asarray(logits[layout]).shape == (96,151936)
    directions = design.make_task_directions(donor_groups, activations)
    norm = directions['common_norm']
    rows = [r for layout in design.LAYOUTS for r in donor_groups[layout]]
    x = np.concatenate([np.asarray(activations[layout],dtype=np.float64) for layout in design.LAYOUTS])
    task_means = {t: x[[i for i,r in enumerate(rows) if r['task']==t]].mean(0) for t in design.prior.TASKS}
    answer_means = {a: x[[i for i,r in enumerate(rows) if r['d']==a]].mean(0) for a in (0,1)}
    answer = same_norm(answer_means[0]-answer_means[1], norm)
    vectors = {'pooled_residual_contrast': directions['pooled'], 'answer_Closed': answer, 'answer_Open': -answer}
    for layout, answer_value in design.POOLS:
        vector = directions['pool_directions'][layout,answer_value]
        vectors[f'task_{layout}_answer{answer_value}_requested'] = vector
        vectors[f'task_{layout}_answer{answer_value}_opposite'] = -vector
    for i in range(2):
        rng = np.random.Generator(np.random.PCG64(191219+i))
        vectors[f'matched_random_{i}'] = same_norm(rng.standard_normal(896),norm)
    assert len(vectors)==13
    z = np.concatenate([np.asarray(logits[layout]) for layout in design.LAYOUTS])
    calibration = fit_head_bias(z,[26884 if r['d']==0 else 5002 for r in rows])
    calibration['by_task']={}
    for task in design.prior.TASKS:
        take=[i for i,r in enumerate(rows) if r['task']==task]
        calibration['by_task'][task]=fit_head_bias(z[take],[26884 if rows[i]['d']==0 else 5002 for i in take])
    calibration['world_bias']=0.
    calibration['task_conditioned']=True
    return dict(vectors=vectors, task_means=task_means, common_norm=norm,
                head_bias=calibration, conditions=list(design.CONDITIONS),
                no_recipient_input=True, semantic_purity_NOT_assumed=True)


def operation(bundle, condition, requested_task):
    assert condition in design.CONDITIONS and requested_task in ('world','old_game','new_game')
    sign = design.patch_sign(requested_task)
    if condition in bundle['vectors']:
        vector = bundle['vectors'][condition]
        # Answer directions are a fixed answer control, not recipient-answer
        # oracle steering. Task and random controls share the task-request gate.
        if not condition.startswith('answer_'):
            vector = sign*vector
        return 'add', vector
    if condition.startswith('mean_task_replacement_'):
        requested = 'new_game' if requested_task == 'world' else requested_task
        if condition.endswith('_opposite'):
            requested = 'old_game' if requested=='new_game' else 'new_game'
        return 'replace', bundle['task_means'][requested]
    assert condition in ('unchanged','calibration_only_head_bias')
    return 'none', None


class PrefillContract:
    """Backend-free once-only patch boundary, including fixed-prefix positions."""
    def __init__(self):
        self.active = False
        self.invocations = 0

    def arm(self, case_ids, prompt_lengths, suffix_lengths, width):
        assert not self.active and len(case_ids)==len(set(case_ids))>0
        assert len(case_ids)==len(prompt_lengths)==len(suffix_lengths)
        assert all(type(n) is int and n>0 for n in prompt_lengths)
        assert all(type(n) is int and n>=0 for n in suffix_lengths)
        assert all(p+s<=width for p,s in zip(prompt_lengths,suffix_lengths))
        self.active=True
        self.invocations=0
        self.case_ids=list(case_ids)
        self.width=width
        self.positions=[width-1-s for s in suffix_lengths]
        return list(self.positions)

    def invoke(self, shape):
        assert self.active and self.invocations==0, 'Exactly one block19 hook per declared prefill'
        assert tuple(shape)==(len(self.case_ids),self.width,896)
        self.invocations+=1
        return list(self.positions)

    def finish(self):
        assert self.active and self.invocations==1, 'Missing or repeated residual patch'
        self.active=False

    def abort(self):
        self.active=False
