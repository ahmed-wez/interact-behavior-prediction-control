"""UNFROZEN V96 remote execution primitives; not a frozen or validated study.

Explicit forward/teacher/generation accounting, complete raw tokens, and a
monitor-only activation boundary support independent continued-learning trials.
No neural execution, parent qualification, warning or runtime result claimed.
"""
from pathlib import Path
import math

from v43_full_selected_overlay_v94 import remote_guard

FIELDS = ('model_calls', 'batch_sequences', 'packed_tokens', 'nonpad_tokens',
          'lm_head_positions', 'backward_calls', 'optimizer_steps',
          'forward_mode_calls', 'tangent_packed_tokens', 'tangent_lm_head_positions')


def validate_teacher_ids(rows, ids, purpose):
    assert ids and len(ids) == len(set(ids)) and set(ids) <= set(rows)
    assert purpose in ('optimization', 'derivative')
    allowed = {'new_training'} if purpose == 'optimization' else {'new_derivative'}
    assert all(rows[k]['group'] in allowed for k in ids), 'No held, monitor, numeric or ground-truth optimization teachers'
    return True


class Ledger:
    def __init__(self):
        self.phase = 'initialization'; self.phases = {}
    def record(self, **values):
        assert set(values) <= set(FIELDS)
        assert all(type(v) is int and v >= 0 for v in values.values())
        cell = self.phases.setdefault(self.phase, {key: 0 for key in FIELDS})
        for key, value in values.items(): cell[key] += value
    def forward(self, n, width, nonpad, positions, tangent=False):
        assert n > 0 and width > 0 and n <= nonpad <= n*width and positions > 0
        self.record(model_calls=1, batch_sequences=n, packed_tokens=n*width,
                    nonpad_tokens=nonpad, lm_head_positions=positions,
                    forward_mode_calls=int(tangent),
                    tangent_packed_tokens=n*width if tangent else 0,
                    tangent_lm_head_positions=positions if tangent else 0)
    def export(self):
        return dict(phases=self.phases,
                    totals={key: sum(v[key] for v in self.phases.values()) for key in FIELDS},
                    forward_mode_calls_already_in_model_calls=True,
                    source_work_counts_not_hardware_FLOPs_or_billed_GPU_seconds=True)


class Runtime:
    def __init__(self, model, tokenizer, data, check, ledger, batch_size):
        remote_guard()
        import torch
        assert torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name()
        assert not model.training and batch_size in (8, 32)
        from v43_full_selected_overlay_v94 import REVISION
        c = model.config
        assert c._commit_hash == REVISION and c.model_type == 'qwen2'
        assert c._attn_implementation == 'eager'
        assert (c.hidden_size, c.intermediate_size, c.num_hidden_layers, c.num_attention_heads,
                c.num_key_value_heads, c.vocab_size) == (896, 4864, 24, 14, 2, 151936)
        assert all(w.dtype == torch.float32 for w in model.parameters())
        from continued_learning_world_v96 import validate
        validate(data)
        assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
        self.torch = torch; self.model = model; self.tok = tokenizer
        self.check = check; self.ledger = ledger; self.batch_size = batch_size
        self.rows = {r['case_id']: r for rr in data['groups'].values() for r in rr}
        assert sum(map(len, data['groups'].values())) == len(self.rows)
        self.tokens = {k: tokenizer.encode(r['prompt'], add_special_tokens=False) for k, r in self.rows.items()}
        self.targets = {k: tokenizer.encode(r['target'], add_special_tokens=False)+[151645] for k, r in self.rows.items()}
        assert all(len(v) == 2 and v[0] in (26884, 5002) for v in self.targets.values())
        self.eos = {151643, 151645}; self.pad = tokenizer.pad_token_id
        configured = model.generation_config.eos_token_id
        assert set(configured if isinstance(configured, list) else [configured]) | {tokenizer.eos_token_id} == self.eos
        assert self.pad is not None

    def encode(self, seqs):
        torch = self.torch; width = max(map(len, seqs))
        x = torch.full((len(seqs), width), self.pad, device='cuda', dtype=torch.long)
        mask = torch.zeros_like(x)
        for i, seq in enumerate(seqs):
            x[i, -len(seq):] = torch.tensor(seq, device='cuda'); mask[i, -len(seq):] = 1
        return x, mask, (mask.cumsum(1)-1).clamp_min(0)

    def prefill(self, seqs, cache=False):
        self.check(); x, mask, pos = self.encode(seqs)
        self.ledger.forward(len(seqs), x.shape[1], sum(map(len, seqs)), len(seqs))
        value = self.model.model(x, attention_mask=mask, position_ids=pos, use_cache=cache)
        prefix = value.last_hidden_state[:, -1]
        return self.model.lm_head(prefix), value.past_key_values, mask, prefix

    def advance(self, top, cache, mask):
        self.check(); torch = self.torch
        pos = mask.sum(1)[:, None]
        mask = torch.cat([mask, torch.ones((len(top), 1), device='cuda', dtype=mask.dtype)], 1)
        self.ledger.forward(len(top), 1, len(top), len(top))
        value = self.model.model(top[:, None], attention_mask=mask, position_ids=pos, past_key_values=cache, use_cache=True)
        return self.model.lm_head(value.last_hidden_state[:, -1]), value.past_key_values, mask

    def teacher_layout(self, ids, purpose):
        validate_teacher_ids(self.rows, ids, purpose)
        torch = self.torch; seqs = [self.tokens[k]+self.targets[k][:-1] for k in ids]
        x, mask, pos = self.encode(seqs); bi, pi, labels, weights = [], [], [], []
        for i, (key, seq) in enumerate(zip(ids, seqs)):
            offset = x.shape[1]-len(seq)
            for j, token in enumerate(self.targets[key]):
                bi.append(i); pi.append(offset+len(self.tokens[key])-1+j)
                labels.append(token); weights.append(1/(len(ids)*len(self.targets[key])))
        tensors = (x, mask, pos, torch.tensor(bi, device='cuda'), torch.tensor(pi, device='cuda'),
                   torch.tensor(labels, device='cuda'), torch.tensor(weights, device='cuda'))
        return tensors, seqs

    def teacher(self, ids, purpose='optimization'):
        self.check(); torch = self.torch
        (x, mask, pos, bi, pi, labels, weights), seqs = self.teacher_layout(ids, purpose)
        self.ledger.forward(len(ids), x.shape[1], sum(map(len, seqs)), len(labels))
        hidden = self.model.model(x, attention_mask=mask, position_ids=pos, use_cache=False).last_hidden_state
        return (torch.nn.functional.cross_entropy(self.model.lm_head(hidden[bi, pi]), labels, reduction='none')*weights).sum()

    def generate(self, ids, capture=None):
        """Return all raw answers; feature capture is monitor-prefill-only.

        No parser, grade, failure threshold or adaptive case exclusion here.
        Ended rows remain in tensor batches and their actual compute is charged.
        """
        import numpy as np
        assert ids and len(set(ids)) == len(ids) and set(ids) <= set(self.rows)
        assert all(self.rows[k]['group'] != 'operator_geometry' for k in ids), 'Reserved future operator probes must not be queried in trajectory collection'
        torch = self.torch; records, batches, feature_chunks = [], [], []
        with torch.no_grad():
            for offset in range(0, len(ids), self.batch_size):
                keys = ids[offset:offset+self.batch_size]; seqs = [self.tokens[k] for k in keys]
                if capture is not None:
                    assert all(self.rows[k]['group'] == 'world_monitor' for k in keys)
                    with capture.batch(keys):
                        logits, cache, mask, prefix = self.prefill(seqs, True)
                        feature_chunks.append(capture.finish(prefix))  # BEFORE argmax or any cache advance.
                else:
                    logits, cache, mask, prefix = self.prefill(seqs, True)
                first = logits.detach()
                vals, top_ids = first.topk(32, dim=1)
                aliases = first[:, [26884, 5002]]
                diagnostic = dict(top_ids=top_ids.cpu().tolist(), top_logits=vals.cpu().tolist(),
                                  canonical_logits=aliases.cpu().tolist(),
                                  first_token_argmax=first.argmax(1).cpu().tolist())
                generated = [[] for _ in keys]; finished = [False]*len(keys); steps = 0
                for step in range(32):
                    self.check(); top = logits.argmax(1); values = top.cpu().tolist(); steps = step+1
                    for j, token in enumerate(values):
                        if not finished[j]:
                            generated[j].append(token); finished[j] = token in self.eos
                    if all(finished) or step == 31: break
                    next_tokens = torch.tensor([self.pad if done else token for done, token in zip(finished, values)], device='cuda')
                    logits, cache, mask = self.advance(next_tokens, cache, mask)
                del cache
                for j, key in enumerate(keys):
                    tokens = generated[j]
                    records.append(dict(case_id=key, tokens=tokens,
                                        text=self.tok.decode(tokens, skip_special_tokens=True),
                                        ended_with_eos=tokens[-1] in self.eos,
                                        capped_without_eos=len(tokens) == 32 and tokens[-1] not in self.eos))
                batches.append(dict(case_ids=list(keys), prompt_width=max(map(len, seqs)),
                                    input_nonpad_tokens=sum(map(len, seqs)), executed_decode_steps=steps,
                                    all_tensor_rows_charged_until_longest_answer=True, **diagnostic))
        features = None
        if capture is not None:
            features = {key: np.concatenate([chunk[key] for chunk in feature_chunks], axis=0) for key in feature_chunks[0]}
            assert all(value.dtype == np.float32 and value.shape == (len(ids), 896) for value in features.values())
        return records, batches, features
