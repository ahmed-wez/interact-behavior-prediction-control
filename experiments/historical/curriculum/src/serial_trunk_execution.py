"""Dense FP64 accumulation for frozen weights and greedy readout from cached histories."""
from contextlib import contextmanager


class FrozenTrunk:
    def __init__(self, model):
        from v43_full_selected_overlay_v94 import remote_guard
        remote_guard()
        import torch
        import torch.nn.functional as F

        if model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError("frozen evaluation-mode checkpoint required")
        self.model = model
        self.torch = torch
        self.linear = F.linear
        self.parameters = {id(p): p for p in model.parameters()}
        self.promoted = {}

    def double(self, p):
        if p is None:
            return None
        key = id(p)
        if self.parameters.get(key) is not p:
            raise ValueError("unexpected mutable weight in frozen trunk")
        if key not in self.promoted:
            self.promoted[key] = p.detach().double()
        return self.promoted[key]

    @contextmanager
    def convention(self):
        import torch.nn.functional as F
        if F.linear is not self.linear:
            raise RuntimeError("nested dense-linear convention")
        def precise(x, weight, bias=None):
            return self.linear(x.double(), self.double(weight), self.double(bias)).to(x.dtype)
        F.linear = precise
        try:
            yield
        finally:
            F.linear = self.linear

    def native_state(self, prefix):
        with self.torch.no_grad(), self.convention():
            ids = self.torch.tensor([prefix], device=self.model.device)
            out = self.model.model(ids, use_cache=False)
            return out.last_hidden_state[0,-1].detach().cpu().numpy().copy()


def generate(trunk, states, prompts, params, check):
    """Greedy generation uses prompt IDs only. Recompute every missing prefix exactly."""
    import numpy as np
    torch = trunk.torch
    head = trunk.double(trunk.model.lm_head.weight)
    keys = list(prompts)
    records = {key: [] for key in keys}
    cost = dict(head_token_rows=0, uncached_histories=0, native_token_rows=0,
                readout_batches=0)
    with torch.no_grad():
        for start in range(0,len(keys),4):
            active = keys[start:start+4]
            for _ in range(32):
                if not active:
                    break
                check()
                batch = []
                for key in active:
                    prefix = tuple(prompts[key]) + tuple(records[key])
                    if prefix not in states:
                        states[prefix] = trunk.native_state(prefix)
                        cost['uncached_histories'] += 1
                        cost['native_token_rows'] += len(prefix)
                    batch.append(states[prefix])
                h = torch.from_numpy(np.stack(batch)).to(trunk.model.device)
                if params is not None:
                    u, v = params
                    h = h + trunk.linear(trunk.linear(h,v).relu(),u)
                logits = trunk.linear(h.double(),head).float()
                if not torch.isfinite(logits).all():
                    raise ArithmeticError("nonfinite generated logits")
                values = logits.argmax(1).tolist()
                cost['head_token_rows'] += len(values)
                cost['readout_batches'] += 1
                for key, value in zip(active,values):
                    records[key].append(value)
                active = [key for key in active if records[key][-1] not in (151643,151645)]
    return records,cost
