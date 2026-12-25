"""Finite constructed-state analysis; no neural model, training, or provider use.

Standard partition refinement tests the proposed information contract. It is
not an implementation of a general neural predictor or evidence of transfer.
"""
from collections import defaultdict, deque
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
STATES = tuple(product(range(2), repeat=3))  # route, fact, output bias
ACTIONS = ('route0', 'route1', 'flip_fact', 'clear_bias')
COUNTS = dict(constructed_transition_evaluations=0, constructed_answer_evaluations=0)


def transition(s, action):
    COUNTS['constructed_transition_evaluations'] += 1
    route, fact, bias = s
    if action == 'route0': route = 0
    elif action == 'route1': route = 1
    elif action == 'flip_fact': fact ^= 1
    elif action == 'clear_bias': bias = 0
    else: raise ValueError(action)
    return route, fact, bias


def answer(s):
    COUNTS['constructed_answer_evaluations'] += 1
    route, fact, bias = s
    return ('Open' if (route & fact) ^ bias else 'Closed', '<EOS>')


def classes(signatures):
    ids = {}
    return {s: ids.setdefault(signatures[s], len(ids)) for s in STATES}


def refine(actions):
    partition = classes({s: answer(s) for s in STATES})
    rounds = [len(set(partition.values()))]
    while True:
        nxt = classes({s: (partition[s], tuple(partition[transition(s, a)]
                                              for a in actions)) for s in STATES})
        rounds.append(len(set(nxt.values())))
        if all((partition[s] == partition[t]) == (nxt[s] == nxt[t])
               for s in STATES for t in STATES):
            return nxt, rounds
        partition = nxt


def distinguishing_test(s, t, actions):
    pending = deque([(s, t, ())]); seen = set()
    while pending:
        a, b, word = pending.popleft()
        if answer(a) != answer(b): return word
        if (a, b) in seen: continue
        seen.add((a, b))
        for action in actions:
            pending.append((transition(a, action), transition(b, action),
                            word + (action,)))
    return None


def run():
    partition, rounds = refine(ACTIONS)
    by_answer = defaultdict(list)
    for s in STATES: by_answer[answer(s)].append(s)
    witnesses = []
    for members in by_answer.values():
        for s, t in product(members, repeat=2):
            if s >= t: continue
            word = distinguishing_test(s, t, ACTIONS)
            assert word is not None
            witnesses.append({'states': [s, t], 'test': word})
    assert len(set(partition.values())) == 8
    # Exact set-valued propagation over the entire enumerated domain contains
    # every concrete trace, including both complete answers when ambiguous.
    sound_checks = 0; abstentions = 0; singleton_predictions = 0
    for initial_answer, members in by_answer.items():
        for length in range(4):
            for word in product(ACTIONS, repeat=length):
                reachable = set(members)
                for action in word:
                    reachable = {transition(s, action) for s in reachable}
                outputs = {answer(s) for s in reachable}
                if len(outputs) > 1: abstentions += 1
                else: singleton_predictions += 1
                for s in members:
                    q = s
                    for action in word: q = transition(q, action)
                    assert answer(q) in outputs
                    sound_checks += 1
    # A compressed observation may be adequate for a smaller intervention set.
    restricted, restricted_rounds = refine(('flip_fact',))
    assert len(set(restricted.values())) < 8
    # Coordinate transport is just a mathematical relabeling sanity check.
    # It is explicitly NOT evidence of different learned neural pathways.
    encode = lambda s: (s[2] ^ s[0], s[1] ^ 1, s[0])
    decode = lambda z: (z[2], z[1] ^ 1, z[0] ^ z[2])
    assert len({encode(s) for s in STATES}) == 8
    for s in STATES:
        assert decode(encode(s)) == s
        for action in ACTIONS:
            assert decode(encode(transition(decode(encode(s)), action))) == transition(s, action)
    # Incomplete calibration cannot identify a never-observed mechanism.
    observed = {(r, v, 0) for r, v in product(range(2), repeat=2)}
    def alternate_answer(s):
        return answer(s) if s in observed else (('Closed', '<EOS>') if answer(s)[0] == 'Open' else ('Open', '<EOS>'))
    assert all(answer(s) == alternate_answer(s) for s in observed)
    assert all(answer(s) != alternate_answer(s) for s in set(STATES)-observed)
    result = dict(
        scope='CONSTRUCTED_FINITE_STATE_CPU_ONLY_NOT_NEURAL_VALIDATION',
        created_utc=datetime.now(timezone.utc).isoformat(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        concrete_states=len(STATES), declared_actions=ACTIONS,
        current_answer_classes=len(by_answer), refined_class_counts=rounds,
        coarsest_closed_classes=len(set(partition.values())),
        equal_current_answer_distinguishing_pairs=witnesses,
        exact_set_propagation_checks=sound_checks,
        ambiguous_forecasts_abstained=abstentions,
        singleton_complete_answer_forecasts=singleton_predictions,
        restricted_actions=['flip_fact'], restricted_class_counts=restricted_rounds,
        coordinate_relabeling_only=True, independent_neural_implementation_tested=False,
        unobserved_mechanism_counterexample={'observed_states':4,'unobserved_states':4,
           'observed_agreements':4,'unobserved_disagreements':4},
        cost={'distinct_full_transition_table_entries':len(STATES)*len(ACTIONS),
              'actual_CPU_primitive_evaluations':dict(COUNTS),
              'full_state_enumeration_assumed':True, 'neural_calls':0,
              'computational_advantage_demonstrated':False},
        novelty='Standard causal abstraction / finite automaton partition refinement; no new theorem claim',
    )
    out=ROOT/'results/causal_state_closure_CPU_20261220.json'
    with out.open('x') as f: json.dump(result,f,indent=2); f.write('\n')
    print(json.dumps({k:result[k] for k in ['scope','refined_class_counts','restricted_class_counts','exact_set_propagation_checks','ambiguous_forecasts_abstained','singleton_complete_answer_forecasts']}))


if __name__ == '__main__': run()
