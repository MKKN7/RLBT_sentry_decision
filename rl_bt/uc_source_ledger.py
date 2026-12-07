"""Read-only, separately timed UC referee/radar observations.

Requires normalized upstream session/identity, extended sequence and acquisition
time. The wire payloads themselves do not supply those metadata. No publishers.
"""
from copy import deepcopy
from dataclasses import dataclass

from rl_bt.uc_advantage_tasks import incoming_multiplier
from rl_bt.uc_radar_protocol import CHANNEL, FIELD_COMMANDS, decode_radar_payload


@dataclass(frozen=True)
class PacketReceipt:
    session_id: str
    sender_id: int
    channel: str
    command: int
    payload: bytes
    sampled_ms: int
    received_ms: int
    sequence: int


def milliseconds(value):
    if type(value) is not int or value < 0:
        raise ValueError('Expected nonnegative integer milliseconds/sequence')
    return value


class UCSourceLedger:
    def __init__(self, *, session_id, sentry_id, radar_id, byte_order, ttl_ms=None):
        if (not isinstance(session_id, str) or not session_id
                or type(sentry_id) is not int or type(radar_id) is not int
                or (sentry_id, radar_id) not in ((7, 9), (107, 109))):
            raise ValueError('Expected a UC session and same-team sentry/radar identities')
        if byte_order not in ('little', 'big'):
            raise ValueError('Explicit validated byte_order required')
        self.session_id, self.sentry_id, self.radar_id = session_id, sentry_id, radar_id
        self.byte_order = byte_order
        self.ttl = dict(referee_self=2000, radar_regular=2000, radar_wireless=1500)
        self.ttl.update(ttl_ms or {})
        if set(self.ttl) != set(CHANNEL.values()) or any(type(v) is not int or v <= 0 for v in self.ttl.values()):
            raise ValueError('Explicit positive per-source TTL required')
        self.locked = False
        self.epoch = None
        self.clock = 0
        self.rows = {}
        self.watermarks = {}

    def _advance(self, at_ms):
        milliseconds(at_ms)
        if at_ms < self.clock:
            raise ValueError('Local receipt/snapshot clock moved backwards')
        self.clock = at_ms

    def set_radio_lock(self, locked, *, at_ms):
        if type(locked) is not bool:
            raise ValueError('Explicit local receiver lock state required')
        self._advance(at_ms)
        if locked != self.locked:
            self.rows = {k: v for k, v in self.rows.items() if v['channel'] != 'radar_wireless'}
            self.watermarks = {k: v for k, v in self.watermarks.items() if k[0] != 'radar_wireless'}
            self.epoch = at_ms if locked else None
        self.locked = locked

    def ingest(self, receipt: PacketReceipt):
        if not isinstance(receipt, PacketReceipt):
            raise TypeError('Expected a reconciled PacketReceipt')
        r = receipt
        for value in (r.sampled_ms, r.received_ms, r.sequence):
            milliseconds(value)
        if r.sampled_ms > r.received_ms:
            raise ValueError('Acquisition time cannot be after receipt')
        if r.session_id != self.session_id:
            raise ValueError('Wrong match session')
        sender = self.sentry_id if r.channel == 'referee_self' else self.radar_id
        if r.sender_id != sender:
            raise ValueError('Wrong source identity')
        values = decode_radar_payload(r.command, r.payload, channel=r.channel, byte_order=self.byte_order)
        self._advance(r.received_ms)
        if r.received_ms-r.sampled_ms > self.ttl[r.channel]:
            return dict(accepted=False, reason='stale_on_arrival')
        if r.channel == 'radar_wireless' and (not self.locked or r.sampled_ms < self.epoch):
            return dict(accepted=False, reason='unlocked_or_old_epoch')
        key = (r.channel, r.command)
        prior = self.watermarks.get(key)
        payload = bytes(r.payload)
        if prior is not None:
            seq, sample, previous_payload = prior
            if r.sequence < seq or r.sampled_ms < sample:
                return dict(accepted=False, reason='out_of_order')
            if r.sequence == seq:
                if sample != r.sampled_ms or previous_payload != payload:
                    raise ValueError('Retransmission changed acquisition time or payload')
                return dict(accepted=False, reason='duplicate')
        self.watermarks[key] = (r.sequence, r.sampled_ms, payload)
        for field, value in values.items():
            self.rows[field] = dict(value=value, sampled_ms=r.sampled_ms, received_ms=r.received_ms,
                                    channel=r.channel, command=r.command, sequence=r.sequence)
        return dict(accepted=True, reason='received')

    def snapshot(self, *, at_ms):
        self._advance(at_ms)
        fields = {}
        for name, command in FIELD_COMMANDS.items():
            channel = CHANNEL[command]
            row = self.rows.get(name)
            age = None if row is None else at_ms-row['sampled_ms']
            valid = row is not None and age <= self.ttl[channel] and row['value'] is not None
            reason = 'missing' if row is None else 'expired' if age > self.ttl[channel] else 'unknown_value'
            fields[name] = dict(value=deepcopy(row['value']) if valid else None, valid=valid,
                                age_ms=age, channel=channel, command=command,
                                sampled_ms=None if row is None else row['sampled_ms'],
                                received_ms=None if row is None else row['received_ms'],
                                sequence=None if row is None else row['sequence'],
                                reason='received' if valid else reason)
            if name.endswith('_xy_m'):
                fields[name]['coordinate_frame'] = 'referee_field_frame_unregistered'
            elif name == 'other_armor_face_fortify_circle_mm':
                fields[name]['coordinate_frame'] = 'enemy_armor_detection_face'
            elif name == 'own_fortify_circle_mm':
                fields[name]['coordinate_frame'] = 'unregistered_fortify_region_mm'
        buff = fields['own_buff']
        multiplier = None
        if buff['valid']:
            value = buff['value']
            try:
                multiplier = incoming_multiplier((value['defense_pct'],), (value['vulnerability_pct'],))
            except ValueError:
                pass
        return dict(at_ms=at_ms, radio_locked=self.locked, radio_epoch_ms=self.epoch, fields=fields,
                    own_incoming_multiplier=multiplier, dispatch_allowed=False,
                    coordinate_frame='referee_field_frame_unregistered',
                    evidence='received telemetry only; no RF demodulation or map registration')
