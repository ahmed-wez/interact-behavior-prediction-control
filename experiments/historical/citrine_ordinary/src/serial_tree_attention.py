"""Pack disjoint branches of one frozen, causal token trie into bounded attention calls."""
from dataclasses import dataclass
import numpy as np
from serial_prefix_store import make_trie


@dataclass
class TreeBlock:
    histories: list
    carry: tuple
    requested: list
    allowed: np.ndarray
    next_carry_slots: list


def tree_blocks(histories, width=128):
    if width < 1:
        raise ValueError("positive block width required")
    root = make_trie(histories)
    nodes = []
    def visit(parent, prefix):
        for token,child in sorted(parent.children.items()):
            path = prefix + (token,)
            nodes.append((path,child.requested))
            visit(child,path)
    visit(root,())
    for start in range(0,len(nodes),width):
        group = nodes[start:start+width]
        first = group[0][0]
        carry = tuple(first[:n] for n in range(1,len(first)))
        paths = [v[0] for v in group]
        columns = dict(zip((*carry,*paths), range(len(carry)+len(paths)), strict=True))
        allow = np.zeros((len(group),len(columns)),dtype=bool)
        for i,path in enumerate(paths):
            allow[i,[columns[path[:n]] for n in range(1,len(path)+1)]]=True
        next_slots = []
        if start+width<len(nodes):
            following = nodes[start+width][0]
            next_slots = [columns[following[:n]] for n in range(1,len(following))]
        yield TreeBlock(paths,carry,[i for i,(_,v) in enumerate(group) if v],allow,next_slots)


def collect_tree_states(model,histories,check,progress,width=128):
    """Remote only. Caller provides the frozen precision convention and global deadline."""
    from v43_full_selected_overlay_v94 import remote_guard
    remote_guard()
    import torch
    from transformers import DynamicCache
    assert not model.training and all(not p.requires_grad for p in model.parameters())
    states = {}
    carry = None
    total_rows = 0
    with torch.no_grad():
        for calls,b in enumerate(tree_blocks(histories,width),1):
            check()
            cache = DynamicCache()
            if carry is not None:
                for layer,(k,v) in enumerate(carry):
                    assert k.shape[-2]==v.shape[-2]==len(b.carry)
                    cache.update(k,v,layer)
            else:
                assert not b.carry
            ids=torch.tensor([[p[-1] for p in b.histories]],device=model.device)
            pos=torch.tensor([[len(p)-1 for p in b.histories]],device=model.device)
            allow=torch.from_numpy(b.allowed).to(model.device)
            bias=torch.zeros_like(allow,dtype=torch.float32).masked_fill_(~allow,torch.finfo(torch.float32).min)
            output=model.model(ids,position_ids=pos,attention_mask=bias[None,None],
                               past_key_values=cache,use_cache=True,return_dict=True)
            if b.requested:
                selected=output.last_hidden_state[0,b.requested].detach().cpu().numpy()
                states.update((b.histories[q],v.copy()) for q,v in zip(b.requested,selected,strict=True))
            carry=None
            if b.next_carry_slots:
                indices=torch.tensor(b.next_carry_slots,device=model.device)
                carry=tuple((k.index_select(2,indices),v.index_select(2,indices)) for k,v in
                            output.past_key_values.to_legacy_cache())
            total_rows+=len(b.histories)
            progress(calls,total_rows)
    return states
