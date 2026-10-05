"""Context conditions: controls that remove inherited state to measure guessability."""
from .core import validate

CONDITIONS = ('full', 'objective_only', 'critical_ablated')


def remove_units(state, removed):
    """Drop units and any reference edges to them, keeping the state schema-valid."""
    removed = set(removed)
    units = [dict(u, refs=[r for r in u['refs'] if r not in removed])
             for u in state['units'] if u['id'] not in removed]
    return validate(dict(state, units=units))


def critical_unit(task):
    unit = task.get('ablation', {}).get('critical_unit')
    if unit not in {u['id'] for u in task['state']['units']}:
        raise ValueError(task['state']['task_id'] + ' has no valid ablation.critical_unit')
    return unit


def removed_units(task, condition):
    state = task['state']
    if condition == 'full':
        return []
    if condition == 'objective_only':
        return [u['id'] for u in state['units'] if u['type'] != 'objective']
    if condition == 'critical_ablated':
        return [critical_unit(task)]
    raise ValueError('Unknown context condition')


def condition_state(task, condition):
    return remove_units(task['state'], removed_units(task, condition))
