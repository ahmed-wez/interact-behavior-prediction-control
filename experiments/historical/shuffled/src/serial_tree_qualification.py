"""Apply the same full-vocabulary witnesses to a small and a full packed trie."""
import time
from serial_cache_qualification import build_qualified_store
from serial_tree_attention import collect_tree_states
from structural_parent_verification_UNFROZEN_20261219 import put
from task_identity_numerics_UNFROZEN_20261219 import FORCED


def build_qualified_tree_store(rt, panels, histories, folder, existing=None):
    if existing is not None:
        # Weights in the readout changed. Recheck the actual stored states
        # against the native, physical-batch and cached reference computations.
        return build_qualified_store(rt,panels,histories,folder,existing=existing)
    witness=set()
    for _,ids,_ in panels:
        for k,forced in zip(ids,FORCED,strict=True):
            prompt=tuple(rt.tokens[k])
            witness.update(prompt+tuple(forced[:n]) for n in range(4))
    def measure(keys,label):
        started=time.monotonic()
        dest=folder.parent/(label+'_progress.json')
        def progress(calls,rows):
            if calls==1 or calls%10==0:
                put(dest,dict(calls=calls,token_rows=rows,seconds=time.monotonic()-started,complete=False))
            rt.check()
        states=collect_tree_states(rt.model,keys,rt.check,progress)
        assert set(states)==keys
        put(folder.parent/(label+'_complete.json'),dict(requested_states=len(states),seconds=time.monotonic()-started))
        return states
    small=measure(witness,'witness_tree')
    build_qualified_store(rt,panels,witness,folder.parent/'witness_only_numerical',existing=small)
    full=measure(set(histories)|witness,'full_tree')
    return build_qualified_store(rt,panels,histories,folder,existing=full)
