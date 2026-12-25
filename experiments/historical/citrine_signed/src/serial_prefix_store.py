"""Radix traversal of frozen-trunk token histories, independent of target labels."""
from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class Node:
    children: dict = field(default_factory=dict)
    requested: bool = False


def make_trie(histories):
    root = Node()
    for history in histories:
        if not history:
            raise ValueError('empty prefix has no readout position')
        node = root
        for token in history:
            node = node.children.setdefault(token, Node())
        node.requested = True
    return root


def sibling_batches(node, batch_limit):
    """Share an exact parent KV. A requested intermediate state does not split a chain."""
    by_length = defaultdict(list)
    for token, child in sorted(node.children.items()):
        chain = [token]
        requests = [0] if child.requested else []
        while len(child.children) == 1:
            token, child = next(iter(child.children.items()))
            chain.append(token)
            if child.requested:
                requests.append(len(chain)-1)
        by_length[len(chain)].append((tuple(chain), tuple(requests), child))
    for _, siblings in sorted(by_length.items()):
        for start in range(0, len(siblings), batch_limit):
            yield siblings[start:start+batch_limit]


def collect_states(histories, evaluate, check, batch_limit=4):
    """evaluate(parent_kv, chains) returns states[B,L,...] and a child-cache row accessor.

    Only fork ancestors stay live during DFS. The caller creates a separate store for
    each checkpoint and convention. Training labels and trainable readout weights
    never enter this traversal.
    """
    if not 1 <= batch_limit <= 4:
        raise ValueError('physical batch size must be between one and four')
    root = make_trie(histories)
    store = {}
    cost = dict(calls=0, new_token_rows=0, reused_parent_token_rows=0)

    def visit(node, prefix, parent):
        for siblings in sibling_batches(node, batch_limit):
            check()
            chains = [s[0] for s in siblings]
            states, child_at = evaluate(parent, chains)
            cost['calls'] += 1
            cost['new_token_rows'] += sum(map(len, chains))
            cost['reused_parent_token_rows'] += len(prefix)*len(chains)
            for i,(chain,positions,child) in enumerate(siblings):
                for pos in positions:
                    value = states[i][pos]
                    store[prefix+chain[:pos+1]] = value.copy() if hasattr(value, "copy") else value
                if child.children:
                    visit(child, prefix+chain, child_at(i))
    visit(root, (), None)
    return store, cost


def remote_evaluator(model):
    """Builds fresh DynamicCache objects on each branch, sharing immutable tensor data only."""
    from v43_full_selected_overlay_v94 import remote_guard
    remote_guard()
    import torch
    from transformers import DynamicCache
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError('prefix caching requires a frozen evaluation-mode model')

    @torch.no_grad()
    def evaluate(parent, chains):
        ids = torch.tensor(chains, device=model.device, dtype=torch.long)
        cache = DynamicCache()
        if parent is not None:
            for layer,(keys,values) in enumerate(parent):
                cache.update(keys.expand(len(chains),-1,-1,-1).contiguous(),
                             values.expand(len(chains),-1,-1,-1).contiguous(),layer)
        result = model.model(input_ids=ids, past_key_values=cache, use_cache=True,
                             return_dict=True)
        states = result.last_hidden_state.detach().cpu().numpy().copy()
        legacy = result.past_key_values.to_legacy_cache()

        def child_at(i):
            return tuple((k[i:i+1],v[i:i+1]) for k,v in legacy)
        return states, child_at
    return evaluate
