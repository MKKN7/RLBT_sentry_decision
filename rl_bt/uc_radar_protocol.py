"""Selected 2027 radar payloads after upstream framing/CRC verification.

These radar-only commands are deliberately separate from the sentry regular
decoder. Bytes do not establish radio lock, acquisition time, or map alignment.
"""
from dataclasses import asdict
import struct

from rl_bt.referee_protocol import RobotBuff, decode_payload

ROSTER = (1, 3, 4, 7)
LENGTHS = {0x0204: 7, 0x020C: 2, 0x020E: 8,
           0x0A01: 24, 0x0A02: 12, 0x0A03: 10, 0x0A04: 12, 0x0A05: 47}
CHANNEL = {command: ('referee_self' if command == 0x0204 else
                     'radar_wireless' if command >= 0x0A00 else 'radar_regular')
           for command in LENGTHS}


def decode_radar_payload(command, payload, *, channel, byte_order):
    if type(command) is not int or command not in LENGTHS:
        raise ValueError('Unsupported selected radar/buff command')
    if channel != CHANNEL[command]:
        raise ValueError('Command is not permitted on this source channel')
    if byte_order not in ('little', 'big'):
        raise ValueError('Explicit validated byte_order required')
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError('Payload must contain bytes')
    if len(payload) != LENGTHS[command]:
        raise ValueError('Payload length does not match 2027 V1.0.0')
    payload = bytes(payload)
    prefix = '<' if byte_order == 'little' else '>'
    if command == 0x0204:
        return {'own_buff': asdict(decode_payload(command, payload, byte_order=byte_order))}
    if command == 0x020C:
        bits, = struct.unpack(prefix + 'H', payload)
        result = {f'other_{role}_marked_vulnerable': bool(bits & (1 << bit))
                  for role, bit in zip(ROSTER, (0, 2, 3, 5))}
        result.update({f'ally_{role}_special_mark': bool(bits & (1 << bit))
                       for role, bit in zip(ROSTER, (6, 8, 9, 11))})
        # This is a threshold flag, not numerical progress or a 15/20% value.
        return result
    if command == 0x020E:
        info, fortify, x, y, radius = struct.unpack(prefix + 'BB3H', payload)
        if (info & 3) > 2:
            raise ValueError('Undefined double-vulnerability chance count')
        level = (info >> 3) & 3
        return dict(double_vulnerability_chances=info & 3,
                    enemy_double_vulnerability_active=bool(info & 4),
                    own_encryption_level=level or None, can_change_key=bool(info & 32),
                    own_fortify_active=bool(fortify & 1), own_fortify_chances=(fortify >> 1) & 7,
                    own_fortify_circle_mm=(x, y, radius))
    if command == 0x0A01:
        words = struct.unpack(prefix + '12H', payload)
        return {f'other_{role}_xy_m': (words[index]/100, words[index+1]/100)
                for role, index in zip(ROSTER, (0, 4, 6, 10))}
    if command in (0x0A02, 0x0A03):
        words = struct.unpack(prefix + f'{len(payload)//2}H', payload)
        slots = (0, 2, 3, 5) if command == 0x0A02 else (0, 1, 2, 4)
        name = 'hp' if command == 0x0A02 else 'allowance'
        # Zero HP alone cannot distinguish absent, penalized, and dead robots.
        return {f'other_{role}_{name}': words[index] for role, index in zip(ROSTER, slots)}
    if command == 0x0A04:
        gold, total, events, terrain = struct.unpack(prefix + 'HHII', payload)
        # Keep documented words as raw bitfields; no inferred ownership or RF truth.
        return dict(other_gold=gold, other_total_gold=total,
                    other_field_events_raw=events & 0xFFFFFF,
                    other_terrain_events_raw=terrain & 0x3FFFFFFF)
    result = {}
    for role, offset in zip(ROSTER, (0, 14, 21, 28)):
        buff = RobotBuff(*struct.unpack_from(prefix + 'BHBBH', payload, offset))
        result[f'other_{role}_buff'] = asdict(buff)
    posture = payload[35]
    if posture > 6:
        raise ValueError('Undefined enemy sentry posture')
    result['other_7_posture'] = posture or None
    for role, offset in zip(ROSTER, (36, 38, 39, 40)):
        if payload[offset] > 3:
            raise ValueError('Undefined enemy primary status')
        result[f'other_{role}_primary_status'] = payload[offset]
    # These coordinates are on the armor detection face, not on the field map.
    result['other_armor_face_fortify_circle_mm'] = struct.unpack_from(prefix + '3H', payload, 41)
    return result


FIELD_COMMANDS = {
    key: command for command, length in LENGTHS.items()
    for key in decode_radar_payload(command, bytes(length), channel=CHANNEL[command], byte_order='little')
}
