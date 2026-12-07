"""Post-freeze descriptive audit; never creates training labels or selects models."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path


def rows(path):
    with gzip.open(path, 'rt') as f:
        return [json.loads(line) for line in f]


def audit(root):
    read = lambda p: json.loads(Path(p).read_text())
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    summary = read(root/'final/summary.json')
    groups, example_rows = {}, []
    for condition, result in summary['conditions'].items():
        groups[condition] = {}
        for name, member in result['members'].items():
            if not name.startswith('full_'):
                continue
            path = root/'final'/f'{condition}_{name}_events.jsonl.gz'
            events = rows(path)
            direct = [r for r in events if r['direct_front_switch']]
            different = [r for r in direct if r['free_on_issue'] and r['different_from_bt_on_issue']]
            metric = lambda values: dict(count=len(values), arrived=sum(r['arrived'] for r in values),
                completed=sum(r['completed'] for r in values), bt_cancelled=sum(r['bt_cancelled'] for r in values))
            groups[condition][name] = dict(direct_front=metric(direct),
                direct_front_different_from_same_proposal_bt=metric(different),
                all_free_goals_different_from_bt=metric([r for r in events
                    if r['free_on_issue'] and r['different_from_bt_on_issue']]),
                switches=member['means']['switches'], deadline_losses=member['means']['deadline_losses'],
                closed_gate_dispatch=member['audit'].get('closed_gate_dispatch', 0),
                mask_errors=member['audit'].get('mask_errors', 0), trace_sha256=sha(path))
            for event in different[:3] or direct[:1]:
                example_rows.append(dict(condition=condition, model=name, **event))
    value = dict(schema='uc_adaptive_action_audit_v1', groups=groups, examples=example_rows,
        summary_sha256=sha(root/'final/summary.json'), frozen_sha256=sha(root/'frozen_selection.json'),
        audit_source_sha256=sha(__file__), used_for_training=False, used_for_selection=False,
        note='Different-from-BT is evaluated at the original proposal, not the later delayed adoption; completion may include teammate contribution.')
    (root/'action_audit.json').write_text(json.dumps(value, indent=2)+'\n')
    print(json.dumps({c: {m: v['direct_front_different_from_same_proposal_bt'] for m, v in values.items()}
                      for c, values in groups.items()}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--trained', type=Path, required=True)
    audit(p.parse_args().trained)
