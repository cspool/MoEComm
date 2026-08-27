"""NVLink-like packet format extensions for dynamic multimem operations."""

import math


DISPATCH = 0
COMBINE = 1


class PacketFormat(object):
    """Paper-derived 16-byte-flit dynamic packet format.

    ``flit0`` contains a 48-bit multimem address, a stage bit, and a 15-bit
    target count.  A target extension flit holds eight 16-bit expert IDs.  The
    quarter-flit term is an amortized byte-enable/link-control cost visible in
    the packet-granularity plot; it exactly reproduces the published 31--78%
    dynamic-address payload-efficiency curve for eight targets.
    """

    ADDRESS_BITS = 48
    TARGET_COUNT_BITS = 15
    TARGET_ID_BITS = 16

    def __init__(self, flit_bytes=16):
        self.flit_bytes = int(flit_bytes)
        if self.flit_bytes != 16:
            raise ValueError("DySHARP packet reconstruction assumes 16B flits")

    def validate_fields(self, multimem_address, stage, targets):
        if not 0 <= int(multimem_address) < (1 << self.ADDRESS_BITS):
            raise ValueError("multimem address does not fit in 48 bits")
        if int(stage) not in (DISPATCH, COMBINE):
            raise ValueError("stage must be DISPATCH(0) or COMBINE(1)")
        if len(targets) >= (1 << self.TARGET_COUNT_BITS):
            raise ValueError("target count does not fit in 15 bits")
        for target in targets:
            if not 0 <= int(target) < (1 << self.TARGET_ID_BITS):
                raise ValueError("expert ID does not fit in 16 bits")

    def target_extension_flits(self, target_count):
        return int(math.ceil(float(target_count) / 8.0))

    def payload_flits(self, payload_bytes):
        return int(math.ceil(float(payload_bytes) / self.flit_bytes))

    def dynamic_overhead_flits(self, target_count):
        return 1.25 + self.target_extension_flits(target_count)

    def explicit_overhead_flits(self, target_count):
        # Average request/response overhead inferred from Fig. 19(a).  At the
        # evaluated eight destinations this is 3.75 flits.
        return 1.75 + float(target_count) / 4.0

    def payload_efficiency(self, payload_bytes, target_count,
                           addressing="dynamic"):
        payload = float(self.payload_flits(payload_bytes))
        if addressing == "dynamic":
            overhead = self.dynamic_overhead_flits(target_count)
        elif addressing == "explicit":
            overhead = self.explicit_overhead_flits(target_count)
        else:
            raise ValueError("addressing must be dynamic or explicit")
        return payload / (payload + overhead)

    def wire_bytes(self, payload_bytes, target_count,
                   addressing="dynamic"):
        efficiency = self.payload_efficiency(
            payload_bytes, target_count, addressing=addressing
        )
        return float(payload_bytes) / efficiency


class DynamicPacket(object):
    def __init__(self, multimem_address, stage, targets, payload_bytes,
                 algebraic_index=None, token_id=None):
        self.multimem_address = int(multimem_address)
        self.stage = int(stage)
        self.targets = tuple(int(target) for target in targets)
        self.payload_bytes = int(payload_bytes)
        self.algebraic_index = (
            int(algebraic_index) if algebraic_index is not None else None
        )
        self.token_id = int(token_id) if token_id is not None else None

    def validate(self, packet_format):
        packet_format.validate_fields(
            self.multimem_address, self.stage, self.targets
        )
        if self.payload_bytes <= 0:
            raise ValueError("payload_bytes must be positive")

    def to_dict(self):
        return {
            "multimem_address": self.multimem_address,
            "stage": "dispatch" if self.stage == DISPATCH else "combine",
            "target_count": len(self.targets),
            "targets": list(self.targets),
            "payload_bytes": self.payload_bytes,
            "algebraic_index": self.algebraic_index,
            "token_id": self.token_id,
        }
