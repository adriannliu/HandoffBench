"""Format treatments and shared starting-state policy."""
import re
from .core import encode, TYPES

STRUCTURED_FORMATS = ('markdown', 'json', 'yaml')
PROSE_FORMATS = ('prose', 'guided_prose')
FORMATS = STRUCTURED_FORMATS + PROSE_FORMATS
PROTOCOLS = ('serialized-v1', 'common-source-v2', 'id-free-v3')

LEGACY_HANDOFF = ('Transfer the complete task state to a new agent with no other context. '
    'Preserve stable IDs, semantic types, values, references, uncertainty, and all task meaning. '
    'Do not execute the task. Return only the state in {format}, matching the input structure. '
    'No wrapper fences or commentary. Valid types: ' + ', '.join(TYPES) + '.')
COMMON = ('Transfer the complete task state to a new agent with no other context. '
          'Preserve all task meaning. Do not execute the task. Return only the handoff. ')
PROSE = ('Write ordinary English paragraphs, choosing your own organization. '
         'Do not use a schema, field-by-field template, headings, bullet lists, or code blocks. '
         'Do not include benchmark unit IDs or schema metadata. '
         'Preserve task-relevant identifiers such as output field names, file paths, and source names. ')
GUIDANCE = ('Before finishing, check that you preserved objectives, hard constraints, preferences, '
            'facts, assumptions and their uncertainty, decisions, unresolved questions, dependencies, '
            'acceptance criteria, artifacts, and provenance wherever present. '
            'Keep distinctions between those categories clear in the prose. ')


def protocol(config):
    selected = config.get('input_protocol', 'id-free-v3' if any(
        f in PROSE_FORMATS for f in config['formats']) else 'serialized-v1')
    if selected not in PROTOCOLS:
        raise ValueError('Unknown input_protocol')
    if selected == 'serialized-v1' and any(f in PROSE_FORMATS for f in config['formats']):
        raise ValueError('Prose requires a shared-source protocol for all format conditions')
    return selected


def initial_payload(state, fmt, selected):
    if selected == 'id-free-v3':
        return encode_public(public_state(state),'json')
    return encode(state, 'json' if selected == 'common-source-v2' else fmt)


def handoff_prompt(fmt, selected):
    if fmt not in FORMATS:
        raise ValueError('Unknown format')
    if selected == 'serialized-v1':
        return LEGACY_HANDOFF.format(format=fmt)
    if selected == 'id-free-v3':
        return public_prompt(fmt)
    if fmt in PROSE_FORMATS:
        return COMMON + PROSE + (GUIDANCE if fmt == 'guided_prose' else '')
    result = (COMMON + 'Preserve the stable IDs, semantic types, structured values and references. '
              'Use the canonical schema with schema_version, task_id, and units; '
              'each unit has id, type, content, value, and refs. '
              'Do not wrap the output in code fences. ')
    if fmt == 'markdown':
        return result + ('Use structured Markdown: # <task_id>, then - schema_version: "1.0"; '
                         'for each unit use ## <id> followed by - type: <JSON literal>, '
                         '- content: <JSON literal>, - value: <JSON literal>, - refs: <JSON literal>. '
                         'Put each heading and field on its own line.')
    return result + 'Serialize the state as ' + fmt.upper() + '.'


def prose_diagnostics(text, selected="common-source-v2"):
    """Surface compliance checks, not a semantic score or a complete grammar validator."""
    issues=[]
    if not text.strip(): issues.append('empty_output')
    if re.search(r'\bHB\d{3}(?:\.U\d{3})?\b',text): issues.append('benchmark_ids')
    if selected == 'id-free-v3':
        if text.lstrip().startswith(('{','[')): issues.append('structured_container')
        if re.fullmatch(r'\s*```(?:json|yaml|yml)\s.*?```\s*',text,re.IGNORECASE|re.DOTALL): issues.append('structured_code_block')
        if re.match(r'^\s*units:\s*(?:\n|\[)',text): issues.append('structured_yaml_document')
        return {'surface_compliant':not issues,'issues':issues,'protocol':selected,'diagnostic_version':'surface-v3.1'}
    if '```' in text: issues.append('code_fence')
    if re.search(r'^\s{0,3}#{1,6}\s',text,re.MULTILINE): issues.append('headings')
    if re.search(r'^\s*(?:[-*+] |\d+[.)] )',text,re.MULTILINE): issues.append('list_items')
    if text.lstrip().startswith(('{','[')): issues.append('structured_container')
    return {'surface_compliant':not issues,'issues':issues}


def public_state(state):
    """Strip evaluator identity only; resolve reference edges to their real content."""
    from .core import validate
    validate(state)
    by_id={u['id']:u for u in state['units']}
    def descriptor(unit):
        return {k:unit[k] for k in ('type','content','value')}
    return {'units':[dict(descriptor(u),references=[descriptor(by_id[r]) for r in u['refs']])
                     for u in state['units']]}


def validate_public(value):
    import json
    if not isinstance(value,dict) or set(value)!={'units'} or not isinstance(value['units'],list):
        raise ValueError('Public state requires a units array')
    def descriptor(u,keys):
        if not isinstance(u,dict) or set(u)!=keys or u['type'] not in TYPES or not isinstance(u['content'],str):
            raise ValueError('Invalid public semantic unit')
        json.dumps(u['value'],allow_nan=False)
    for u in value['units']:
        descriptor(u,{'type','content','value','references'})
        if not isinstance(u['references'],list): raise ValueError('references must be a list')
        for r in u['references']: descriptor(r,{'type','content','value'})
    return value


def encode_public(state,fmt):
    import json
    import yaml
    validate_public(state)
    if fmt=='json': return json.dumps(state,indent=2,ensure_ascii=False)
    if fmt=='yaml': return yaml.safe_dump(state,sort_keys=False,allow_unicode=True)
    if fmt!='markdown': raise ValueError('Public serialization requires a structured format')
    lines=['# Task handoff']
    for i,u in enumerate(state['units'],1):
        lines+=['',f'## Unit {i}']
        lines+=['- '+k+': '+json.dumps(u[k],ensure_ascii=False) for k in ('type','content','value','references')]
    return '\n'.join(lines)


def decode_public(text,fmt):
    import json
    import yaml
    from .core import _unique, UniqueLoader
    if fmt=='json': value=json.loads(text,object_pairs_hook=_unique)
    elif fmt=='yaml': value=yaml.load(text,Loader=UniqueLoader)
    elif fmt=='markdown':
        value={'units':[]};current=None;title=False
        key=None;parts=[]
        def finish():
            nonlocal key,parts
            if key is not None:
                if key in current: raise ValueError('Duplicate public field')
                current[key]=json.loads('\n'.join(parts),object_pairs_hook=_unique)
                key=None;parts=[]
        for line in text.splitlines():
            if not line.strip(): continue
            if line=='# Task handoff' and not title and not value['units']:
                title=True
            elif re.fullmatch(r'## Unit \d+',line) and title:
                finish()
                current={};value['units'].append(current)
            elif line.startswith('- ') and ': ' in line and current is not None:
                finish()
                key,raw=line[2:].split(': ',1)
                parts=[raw]
            elif key is not None:
                parts.append(line)
            else: raise ValueError('Invalid public Markdown')
        finish()
        if not title: raise ValueError('Missing public Markdown title')
    else: raise ValueError('Unknown public format')
    return validate_public(value)


def public_prompt(fmt):
    if fmt in PROSE_FORMATS:
        return COMMON + ('Write an ordinary English handoff with your own organization. '
            'Headings and bullets are allowed. No schema or field-by-field serialization is required; '
            'do not replace the handoff with a JSON or YAML document. '
            'Preserve task-relevant identifiers, output field names, paths and source names. ') + (GUIDANCE if fmt=='guided_prose' else '')
    instruction=(COMMON + 'Use an object with a units array. Each unit has type, content, value, '
        'and references. References are descriptions of the linked units, each containing type, '
        'content, and value; preserve these relationships and their source identities. '
        'Do not add benchmark IDs or schema metadata. Do not wrap the output in code fences. ')
    if fmt=='markdown':
        return instruction + ('Use # Task handoff followed by ## Unit 1, ## Unit 2, and so on. '
            'Under each unit write - type: <JSON literal>, - content: <JSON literal>, '
            '- value: <JSON literal>, and - references: <JSON literal>. Start each field on its own line; JSON values may span multiple lines. '
            'Unit numbers are local display order, not semantic identifiers.')
    return instruction + 'Serialize as '+fmt.upper()+'.'
