"""Matched full-response teacher loss for the date-selection learning pilot."""
from itertools import combinations_with_replacement, product
from math import isfinite

from operand_counterfactual_objective import components


def make_tiles(family, scene, template, render, label):
    """Yield each unordered factual pair with its ordered-pair multiplicity."""
    if family not in ('Citrine', 'Quartz'):
        raise ValueError('Unknown game')
    facts = list(product((0, 1), repeat=2))
    for selected, card in product((0, 1), repeat=2):
        for left, right in combinations_with_replacement(facts, 2):
            pair = (left + (card,), right + (card,))
            prompts, answers = [], []
            for query, swap in product((0, 1), repeat=2):
                today, earlier = pair[swap], pair[1-swap]
                prompts.append(render(family, selected, today, earlier, query, template, scene))
                answers.append(label(family, selected, earlier if query else today))
            yield dict(prompts=prompts, answers=answers, multiplicity=1 if left==right else 2,
                       selected=selected, card=card, facts=(left,right))


def teacher_loss(answer_logits, eos_logits, answers, answer_ids, eos_id,
                 auxiliary_weight=1.0, nuisance_weight=1.0, *, pairing_only=False):
    """One four-prompt tile. EOS logits must follow each gold answer prefix.

    The caller averages tile losses with their sampling weights. Passing zero
    auxiliary weight gives ordinary teacher forcing on identical histories.
    """
    import torch
    from torch.nn import functional as F

    if answer_logits.ndim!=2 or answer_logits.shape!=eos_logits.shape or len(answer_logits)!=4:
        raise ValueError('Expected four equally sized answer and EOS score vectors')
    if len(answers)!=4 or any(type(v) is not int or v not in (0,1) for v in answers):
        raise ValueError('Expected four binary target labels')
    if list(answers)!=[answers[0],answers[1],answers[1],answers[0]]:
        raise ValueError('Tile labels must match the date-major swap order')
    if len(answer_ids)!=2 or len(set((*answer_ids,eos_id)))!=3 or any(
            type(i) is not int or not 0<=i<answer_logits.shape[1] for i in (*answer_ids,eos_id)):
        raise ValueError('Invalid Closed/Open/EOS token mapping')
    if any(not isfinite(w) or w<0 for w in (auxiliary_weight,nuisance_weight)):
        raise ValueError('Loss weights must be finite and nonnegative')
    scores=answer_logits.double()
    labels=torch.tensor([answer_ids[b] for b in answers],device=scores.device)
    token=(F.cross_entropy(scores,labels)+F.cross_entropy(eos_logits.double(),
           torch.full_like(labels,eos_id)))/2
    joint,date,placement=components(scores[:,answer_ids[1]]-scores[:,answer_ids[0]])
    response=(joint.square() if answers[0]==answers[1]
              else F.softplus(-(2*answers[0]-1)*joint))
    auxiliary=response+nuisance_weight*(date.square()+placement.square())
    if pairing_only:
        # Use only within-label pairs. On a stay tile all six pairs qualify;
        # on a switch tile only the two diagonals qualify. Divisors use the
        # same contrast scale as the full objective.
        if nuisance_weight!=1:
            raise ValueError('The matched pairing baseline requires unit nuisance weight')
        margins=scores[:,answer_ids[1]]-scores[:,answer_ids[0]]
        diffs=[(margins[i]-margins[j]).square() for i in range(4)
               for j in range(i) if answers[i]==answers[j]]
        auxiliary=sum(diffs)/(16 if len(diffs)==6 else 8)
    return token+auxiliary_weight*auxiliary,token,auxiliary
