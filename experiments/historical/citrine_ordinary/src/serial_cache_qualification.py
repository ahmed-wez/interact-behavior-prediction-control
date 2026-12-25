"""Compare the actual acquisition trie with the historical full-vocabulary witnesses."""
import hashlib
import time

import numpy as np

from serial_prefix_store import collect_states, remote_evaluator
from structural_parent_verification_UNFROZEN_20261219 import numerics, put
from task_identity_numerics_UNFROZEN_20261219 import FORCED, comparison


def build_qualified_store(rt, panels, histories, folder, existing=None):
    """panels contains (name, eight case IDs, physical width). Return states only on pass.

    Caller sets the same dense-linear convention for the *entire* scope, including
    the reference forwards and vocabulary head. Every compared state comes from
    the traversal that will actually supply the acquisition stage.
    """
    from v43_full_selected_overlay_v94 import remote_guard
    remote_guard()
    if len(panels) < 2 or len({name for name, _, _ in panels}) != len(panels):
        raise ValueError("historical and disjoint qualification panels required")
    used = set()
    keys = set(map(tuple, histories))
    streams = {}
    for name, ids, width in panels:
        prompts = [tuple(rt.tokens[k]) for k in ids]
        if len(set(prompts)) != 8 or used.intersection(prompts) or max(map(len, prompts)) > width:
            raise ValueError("invalid or repeated numerical witness")
        used.update(prompts)
        streams[name] = [[prompt + suffix[:step] for prompt, suffix in zip(prompts, FORCED)]
                         for step in range(4)]
        for step_keys in streams[name]:
            keys.update(step_keys)
    folder.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    if existing is None:
        evaluate = remote_evaluator(rt.model)
        completed_calls = 0
        token_rows = 0
        def measured(parent, chains):
            nonlocal completed_calls, token_rows
            result = evaluate(parent, chains)
            completed_calls += 1
            token_rows += sum(map(len,chains))
            if completed_calls == 1 or completed_calls % 100 == 0:
                put(folder/'progress.json',dict(calls=completed_calls,token_rows=token_rows,
                                               elapsed_seconds=time.monotonic()-started))
            return result
        states, cost = collect_states(keys, measured, rt.check)
    else:
        states, cost = existing, dict(reused_qualified_store=True)
    if not keys.issubset(states):
        raise ValueError("incomplete prefix store")
    summary = dict(cost=cost, seconds=time.monotonic()-started, keys=len(keys),
                   complete=False, passed=False, panels={})
    put(folder/'cache_checks.json', summary)
    original_width = rt.width
    try:
        with rt.torch.no_grad():
            for name, ids, width in panels:
                rt.check()
                rt.width = width
                path = folder/name
                with rt.operation('serial_cache_' + name):
                    baseline = numerics(rt, ids, path)
                cells = []
                summary['panels'][name] = dict(reference_pass=baseline['passed'], cells=cells)
                for step, witness in enumerate(baseline['cells']):
                    rt.check()
                    with np.load(path/witness['file'], allow_pickle=False) as arrays:
                        reference = arrays['reference']
                    histories_at_step = streams[name][step]
                    logits = []
                    for start in (0, 4):
                        h = np.stack([states[k] for k in histories_at_step[start:start+4]])
                        logits.append(rt.model.lm_head(rt.torch.from_numpy(h).to(rt.model.device)).cpu().numpy())
                    observed = np.concatenate(logits)
                    verdict = comparison(reference, observed)
                    export = path/f'trie_{step}.npz'
                    np.savez_compressed(export, trie_xor=reference.view('<u4') ^ observed.view('<u4'))
                    cells.append(dict(step=step, **verdict, file=export.name,
                                      sha256=hashlib.sha256(export.read_bytes()).hexdigest()))
                    put(folder/'cache_checks.json', summary)
                if not baseline['complete'] or not baseline['passed'] or not all(c['passed'] for c in cells):
                    raise ArithmeticError(f"cache equivalence failed on {name}")
        summary.update(complete=True, passed=True)
        return states
    finally:
        rt.width = original_width
        summary['including_reference_seconds'] = time.monotonic()-started
        put(folder/'cache_checks.json', summary)
