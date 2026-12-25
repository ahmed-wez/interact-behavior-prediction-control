"""Construct a successor training stream from a frozen predecessor's schedule."""
from independent_function_acquisition_UNFROZEN_20261220 import validate
from independent_operator_foundation_v83 import scene
from independent_site_learning_data_UNFROZEN_20261218 import TRAIN_LAYOUTS, row


def counterbalance(data):
    lookup = {r['case_id']:r for r in data['groups']['training']}
    train, schedule = [], []
    for batch in data['schedule']:
        keys = []
        for old_key in batch['case_ids']:
            old = lookup[old_key]
            index = int(old['scene_unit'].rsplit('_',1)[1])
            layout = TRAIN_LAYOUTS[(batch['epoch']+index+old['order']+old['m']//2)%3]
            sc = scene(data['seed'], index, f"acquisition_{data['seed']}_{data['intended_task']}_training")
            new = row(sc,old['task'],old['a'],old['b'],old['m'],old['order'],layout,old['physical_state'])
            assert all(new[k]==old[k] for k in ('scene_unit','task','a','b','m','order','physical_state','d','target'))
            train.append(dict(new,group='training'))
            keys.append(new['case_id'])
        schedule.append(dict(batch,case_ids=keys))
    corrected = dict(data,groups=dict(data['groups'],training=train),schedule=schedule)
    validate(corrected)
    return corrected
