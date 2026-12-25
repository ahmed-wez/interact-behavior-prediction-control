"""Functional two-site derivative qualification for the complete paired training objective."""
from date_tile_training import teacher_loss
from feature_generator_updates import batch_scores
from operand_derivative_gate import check_derivatives


def functional_loss(module, names, check):
    from torch.func import functional_call
    def evaluate(*values):
        check()
        substitutions=dict(zip(names,values,strict=True))
        return functional_call(module,substitutions,())
    return evaluate


def qualify_pair_derivatives(model,pair,encode,weight,seed,check,record,*,pairing_only=False):
    from v43_full_selected_overlay_v94 import remote_guard
    from feature_generator_contract import parameter_names, verify_parameters
    remote_guard()
    import torch
    if [tile['selected'] for tile in pair]!=[0,1]:
        raise ValueError('A derivative probe requires both parts of the optimizer step')
    class PairObjective(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk=model

        def forward(self):
            losses=[]
            for tile in pair:
                check()
                a,e=batch_scores(self.trunk,tile,encode)
                losses.append(teacher_loss(a,e,tile['answers'],(26884,5002),151645,weight,pairing_only=pairing_only)[0])
            return (losses[0]+losses[1])/2

    module=PairObjective()
    names=tuple('trunk.'+name for name in parameter_names())
    verify_parameters(model)
    params=tuple(module.get_parameter(name) for name in names)
    if {id(p) for p in params}!={id(p) for p in model.parameters() if p.requires_grad}:
        raise ValueError('Unexpected optimization parameters')
    return check_derivatives(functional_loss(module,names,check),params,seed,check,record)
