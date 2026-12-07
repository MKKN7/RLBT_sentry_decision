"""Randomized non-contact source-isolation replay, without training or scoring.

All delays/losses below are engineering fixtures, not measured link statistics.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from rl_bt.uc_radar_protocol import CHANNEL, LENGTHS
from rl_bt.uc_source_ledger import PacketReceipt, UCSourceLedger

CONDITIONS = ('healthy', 'jitter', 'radio_gap', 'referee_gap', 'joint_gap')


def payload(command, tick):
    if command == 0x0204:
        return struct.pack('<BHBBH', 0, 50, 25, (0, 15, 30, 100)[tick % 4], 100)
    if command == 0x020E:
        return struct.pack('<BB3H', (tick % 3) | (4 if tick % 2 else 0) | 8, 0, 0, 0, 0)
    if command == 0x020C:
        return struct.pack('<H', (1 << 5) if tick % 2 else 0)
    if command == 0x0A01:
        return struct.pack('<12H', 100+tick, 200, 0, 0, 300, 400, 500, 600, 0, 0, 700, 800)
    if command == 0x0A03:
        return struct.pack('<5H', 100, 200, 300, 0, max(0, 400-tick))
    if command == 0x0A04:
        return struct.pack('<HHII', 1000-tick, 1000+tick, 0, 0)
    if command == 0x0A05:
        data = bytearray(47)
        for offset in (0, 14, 21, 28):
            struct.pack_into('<BHBBH', data, offset, 0, 50, 25, (15, 20, 30, 40)[tick % 4], 100)
        data[35] = 1+tick % 6
        return bytes(data)
    return struct.pack('<6H', max(0, 400-tick), 0, 300, 200, 0, 100)


def replay(seed, condition):
    rng = np.random.default_rng(seed)
    events = []
    for tick, sampled in enumerate(range(0, 12_001, 500)):
        for command in LENGTHS:
            channel = CHANNEL[command]
            delay = int(rng.choice([50, 250, 800, 1800]))
            drop = rng.random() < .1
            if condition == 'healthy':
                delay, drop = 50, False
            if channel == 'referee_self' and condition in ('referee_gap', 'joint_gap') and 2000 <= sampled < 6000:
                drop = True
            # A delayed packet from the old lock epoch may still arrive after relock.
            if channel == 'radar_wireless' and condition in ('radio_gap', 'joint_gap') and 2000 <= sampled < 6000:
                drop = sampled != 5500
            if not drop:
                receipt = PacketReceipt('synthetic', 7 if channel == 'referee_self' else 9,
                                        channel, command, payload(command, tick), sampled, sampled+delay, tick)
                events.append((receipt.received_ms, 1, receipt))
    lock_events = [(0, 0, True)]
    if condition in ('radio_gap', 'joint_gap'):
        lock_events += [(2000, 0, False), (6000, 0, True)]
        # Fresh by TTL, sampled in the old epoch: it must not restore enemy HP.
        old = PacketReceipt('synthetic', 9, 'radar_wireless', 0x0A02,
                            payload(0x0A02, 11), 5900, 6010, 9999)
        events.append((6010, 1, old))
    events += lock_events + [(t, 2, None) for t in range(0, 14_001, 100)]
    store = UCSourceLedger(session_id='synthetic', sentry_id=7, radar_id=9, byte_order='little')
    counts = Counter()
    traces = {}
    for at, kind, item in sorted(events, key=lambda e: (e[0], e[1])):
        if kind == 0:
            store.set_radio_lock(item, at_ms=at)
        elif kind == 1:
            status = store.ingest(item)
            counts[status['reason']] += 1
        else:
            snap = store.snapshot(at_ms=at)
            wireless = [v for v in snap['fields'].values() if v['channel'] == 'radar_wireless']
            if not snap['radio_locked']:
                assert not any(v['valid'] for v in wireless)
                counts['unlocked_snapshots'] += 1
            for value in snap['fields'].values():
                assert not value['valid'] or 0 <= value['age_ms'] <= store.ttl[value['channel']]
                assert value['valid'] or value['value'] is None
            assert not snap['dispatch_allowed']
            traces[at] = {
                channel: {k: v for k, v in snap['fields'].items() if v['channel'] == channel}
                for channel in ('referee_self', 'radar_regular', 'radar_wireless')}
            counts['snapshots'] += 1
    return traces, counts


def audit(out, identities):
    out.mkdir(parents=True, exist_ok=False)
    totals = {c: Counter() for c in CONDITIONS}
    comparisons = 0
    for seed in range(96401, 96401+identities):
        runs = {}
        for condition in CONDITIONS:
            runs[condition], count = replay(seed, condition)
            totals[condition].update(count)
        for at in runs['jitter']:
            for a, b, source in (
                ('jitter', 'radio_gap', 'referee_self'),
                ('referee_gap', 'joint_gap', 'referee_self'),
                ('jitter', 'referee_gap', 'radar_wireless'),
                ('radio_gap', 'joint_gap', 'radar_wireless'),
                ('jitter', 'joint_gap', 'radar_regular'),
            ):
                assert runs[a][at][source] == runs[b][at][source], (seed, at, a, b, source)
                comparisons += 1
    assert totals['jitter']['out_of_order'] > 0
    assert totals['jitter']['stale_on_arrival'] > 0
    assert totals['radio_gap']['unlocked_or_old_epoch'] >= identities
    sources = ['rl_bt/uc_radar_protocol.py', 'rl_bt/uc_source_ledger.py',
               'rl_bt/uc_pressure_source_shadow.py', 'scripts/audit_uc_sources_and_buffs.py']
    result = dict(passed=True, identities=identities, conditions=list(CONDITIONS),
                  histories=identities*len(CONDITIONS), source_isolation_equalities=comparisons,
                  totals={k: dict(v) for k, v in totals.items()},
                  source_sha256={p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sources},
                  evidence='synthetic byte payload and receipt replay only',
                  delays_ms=[50, 250, 800, 1800], packet_drop_probability=.1,
                  physical_measurements=False, training_rows=0, reward_or_win_rate_evaluated=False,
                  current_frozen_actor_consumes_buffs=False, deployment='shadow_only')
    (out/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--identities', type=int, default=128)
    args = parser.parse_args()
    if args.identities <= 0:
        parser.error('identities must be positive')
    audit(args.out, args.identities)
