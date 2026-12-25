"""One high-precision frozen trunk with an explicit FP32 trainable-readout boundary."""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

from serial_trunk_execution import FrozenTrunk


class PrecisionTrunk(FrozenTrunk):
    @contextmanager
    def convention(self):
        from v43_full_selected_overlay_v94 import remote_guard
        remote_guard()
        import torch
        from transformers.models.qwen2 import modeling_qwen2 as hf

        core = self.model.model
        rotary = core.rotary_emb
        if rotary.rope_type != 'default' or self.model.config._attn_implementation != 'eager':
            raise ValueError('Only fixed-frequency Qwen2 eager attention is qualified')

        def norm(layer, hidden):
            assert hidden.dtype == torch.float64
            variance = hidden.square().mean(dim=-1, keepdim=True)
            normalized = hidden * (variance + layer.variance_epsilon).rsqrt()
            answer = self.double(layer.weight) * normalized
            # All cache, readout-derivative and generation consumers share this boundary.
            return answer.float() if layer is core.norm else answer

        def angles(hidden, position_ids):
            assert hidden.dtype == torch.float64
            phase = position_ids.double().unsqueeze(-1) * rotary.inv_freq.double()
            phase = torch.cat((phase,phase),dim=-1)
            return phase.cos()*rotary.attention_scaling, phase.sin()*rotary.attention_scaling

        def attend(module,query,key,value,attention_mask,scaling,dropout=0.0,**kwargs):
            assert not module.training and dropout == 0.0 and kwargs.get('sliding_window') is None
            assert query.dtype == key.dtype == value.dtype == torch.float64
            keys = hf.repeat_kv(key,module.num_key_value_groups)
            values = hf.repeat_kv(value,module.num_key_value_groups)
            scores = (query @ keys.transpose(-1,-2)) * scaling
            if attention_mask is not None:
                scores = scores + attention_mask[:,:,:,:keys.shape[-2]]
            weights = scores.softmax(dim=-1)
            return (weights @ values).transpose(1,2).contiguous(),weights

        with ExitStack() as restore:
            restore.enter_context(super().convention())
            handle = core.embed_tokens.register_forward_hook(lambda module,args,out: out.double())
            restore.callback(handle.remove)
            restore.enter_context(patch.object(hf.Qwen2RMSNorm,'forward',norm))
            restore.enter_context(patch.object(rotary,'forward',angles))
            restore.enter_context(patch.object(hf,'eager_attention_forward',attend))
            yield
