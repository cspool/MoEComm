"""BookSim2-inspired full-duplex NVLink/NVSwitch event model.

The implementation models the paper-visible behavior needed by DySHARP:
flits, request/response VCs, finite VC depth accounting, output-port queues,
target-aware multicast, and switch reduction.  It is deliberately compact;
it is not presented as the authors' unavailable customized BookSim2 source.
"""

import bisect
import math

from .packet import COMBINE, DISPATCH, PacketFormat


class TimelineResource(object):
    """A serial resource whose reservations may be inserted out of call order."""

    def __init__(self, name, bandwidth_bytes_per_second, latency_us,
                 virtual_channels=16, request_virtual_channels=8,
                 vc_depth_flits=256, flit_bytes=16):
        self.name = str(name)
        self.bandwidth = float(bandwidth_bytes_per_second)
        self.latency_us = float(latency_us)
        self.virtual_channels = int(virtual_channels)
        self.request_virtual_channels = int(request_virtual_channels)
        self.vc_depth_flits = int(vc_depth_flits)
        self.flit_bytes = int(flit_bytes)
        self.intervals = []
        self.bytes = 0.0
        self.busy_us = 0.0
        self.queue_wait_us = 0.0
        self.backpressure_packets = 0
        self.vc_packets = [0] * self.virtual_channels
        self.vc_bytes = [0.0] * self.virtual_channels
        self.vc_backpressure = [0] * self.virtual_channels
        self.last_vc = None

    def reserve(self, earliest_us, wire_bytes, traffic_class="request"):
        earliest_us = float(earliest_us)
        wire_bytes = float(wire_bytes)
        if wire_bytes < 0:
            raise ValueError("wire bytes cannot be negative")
        serialization_us = wire_bytes / self.bandwidth * 1.0e6
        duration_us = serialization_us + self.latency_us
        if traffic_class == "request":
            eligible_vcs = range(0, self.request_virtual_channels)
        elif traffic_class == "response":
            eligible_vcs = range(
                self.request_virtual_channels, self.virtual_channels
            )
        else:
            raise ValueError("traffic_class must be request or response")
        vc = min(
            eligible_vcs,
            key=lambda index: (
                self.vc_packets[index], self.vc_bytes[index], index
            ),
        )
        start_us = earliest_us
        for start, end in self.intervals:
            if start_us + duration_us <= start:
                break
            if start_us < end:
                start_us = end
        end_us = start_us + duration_us
        bisect.insort(self.intervals, (start_us, end_us))
        self.bytes += wire_bytes
        self.busy_us += serialization_us
        self.queue_wait_us += start_us - earliest_us
        flits = int(math.ceil(wire_bytes / self.flit_bytes))
        self.vc_packets[vc] += 1
        self.vc_bytes[vc] += wire_bytes
        self.last_vc = vc
        if flits > self.vc_depth_flits:
            self.backpressure_packets += 1
            self.vc_backpressure[vc] += 1
        return start_us, end_us

    @property
    def makespan_us(self):
        return max((end for _, end in self.intervals), default=0.0)

    def stats(self):
        return {
            "resource": self.name,
            "bytes": self.bytes,
            "busy_us": self.busy_us,
            "queue_wait_us": self.queue_wait_us,
            "makespan_us": self.makespan_us,
            "reservations": len(self.intervals),
            "backpressure_packets": self.backpressure_packets,
            "vc_packets": list(self.vc_packets),
            "vc_bytes": list(self.vc_bytes),
            "vc_backpressure": list(self.vc_backpressure),
        }


class SwitchFabric(object):
    """Aggregated NVL32/64 fat-tree with one full-bandwidth port per GPU."""

    def __init__(self, hardware):
        self.hardware = hardware
        self.packet_format = PacketFormat(hardware.flit_bytes)
        latency_us = hardware.link_latency_ns / 1000.0
        bandwidth = hardware.direction_bandwidth_bytes_per_second
        common = dict(
            bandwidth_bytes_per_second=bandwidth,
            latency_us=latency_us,
            virtual_channels=hardware.virtual_channels,
            request_virtual_channels=hardware.request_virtual_channels,
            vc_depth_flits=hardware.vc_depth_flits,
            flit_bytes=hardware.flit_bytes,
        )
        self.up = [
            TimelineResource("gpu%d->switch" % gpu, **common)
            for gpu in range(hardware.logical_gpus)
        ]
        self.down = [
            TimelineResource("switch->gpu%d" % gpu, **common)
            for gpu in range(hardware.logical_gpus)
        ]
        self.events = []
        self.reduction_buffer_peak_bytes = 0
        self.reduction_evictions = 0
        self.multicast_replications = 0
        self.reduction_operations = 0

    def expert_gpu(self, expert_id, total_experts):
        experts_per_gpu = self.hardware.experts_per_gpu(total_experts)
        return min(int(expert_id) // experts_per_gpu,
                   self.hardware.logical_gpus - 1)

    def _event(self, stage, operation, resource, start, end, wire_bytes,
               token_id=None, details=None):
        event = {
            "stage": stage,
            "operation": operation,
            "resource": resource,
            "start_us": float(start),
            "end_us": float(end),
            "duration_us": float(end) - float(start),
            "wire_bytes": float(wire_bytes),
            "token_id": token_id,
            "details": details or {},
        }
        self.events.append(event)
        return event

    def schedule_multicast(self, source_gpu, targets, total_experts,
                           payload_bytes, earliest_us=0.0, token_id=None,
                           multimem_address=0):
        source_gpu = int(source_gpu)
        targets = tuple(int(target) for target in targets)
        groups = {}
        for expert in targets:
            gpu = self.expert_gpu(expert, total_experts)
            groups.setdefault(gpu, []).append(expert)
        remote_groups = dict(
            (gpu, experts) for gpu, experts in groups.items()
            if gpu != source_gpu
        )
        if not remote_groups:
            return {
                "completion_us": float(earliest_us),
                "destination_completion_us": dict(
                    (gpu, float(earliest_us)) for gpu in groups
                ),
                "groups": groups,
            }

        request_wire = self.packet_format.wire_bytes(
            payload_bytes, len(targets), addressing="dynamic"
        )
        up_start, up_end = self.up[source_gpu].reserve(
            earliest_us, request_wire, traffic_class="request"
        )
        self._event(
            "Dispatch", "dymultimem.st/source", self.up[source_gpu].name,
            up_start, up_end, request_wire, token_id,
            {"targets": list(targets), "multimem_address": multimem_address},
        )
        destination_completion = {}
        for gpu, local_targets in sorted(groups.items()):
            if gpu == source_gpu:
                destination_completion[gpu] = float(earliest_us)
                continue
            replica_wire = self.packet_format.wire_bytes(
                payload_bytes, len(local_targets), addressing="dynamic"
            )
            start, end = self.down[gpu].reserve(
                up_end, replica_wire, traffic_class="request"
            )
            self._event(
                "Dispatch", "switch/multicast", self.down[gpu].name,
                start, end, replica_wire, token_id,
                {"trimmed_targets": list(local_targets),
                 "source_gpu": source_gpu},
            )
            destination_completion[gpu] = end
            self.multicast_replications += 1
        return {
            "completion_us": max(destination_completion.values()),
            "destination_completion_us": destination_completion,
            "groups": groups,
        }

    def schedule_reduction(self, source_gpu, contributors, total_experts,
                           payload_bytes, earliest_us=0.0, token_id=None,
                           multimem_address=0):
        """Schedule dymultimem.ld_reduce request, responses, and final result."""
        source_gpu = int(source_gpu)
        contributors = tuple(int(expert) for expert in contributors)
        groups = {}
        for expert in contributors:
            gpu = self.expert_gpu(expert, total_experts)
            groups.setdefault(gpu, []).append(expert)

        # The load-reduce request is a single upstream dynamic request and is
        # multicast to contributor GPUs.  A minimum 16B operand represents the
        # address/control flit when the request has no data payload.
        request_payload = self.hardware.flit_bytes
        request_wire = self.packet_format.wire_bytes(
            request_payload, len(contributors), addressing="dynamic"
        )
        req_start, req_end = self.up[source_gpu].reserve(
            earliest_us, request_wire, traffic_class="request"
        )
        self._event(
            "Combine", "dymultimem.ld_reduce/request",
            self.up[source_gpu].name, req_start, req_end, request_wire,
            token_id,
            {"targets": list(contributors),
             "multimem_address": multimem_address},
        )

        response_ends = []
        buffered = 0
        for gpu, local_experts in sorted(groups.items()):
            request_arrival = req_end
            if gpu != source_gpu:
                local_request_wire = self.packet_format.wire_bytes(
                    request_payload, len(local_experts), addressing="dynamic"
                )
                start, request_arrival = self.down[gpu].reserve(
                    req_end, local_request_wire, traffic_class="request"
                )
                self._event(
                    "Combine", "switch/reduction-route",
                    self.down[gpu].name, start, request_arrival,
                    local_request_wire, token_id,
                    {"trimmed_targets": list(local_experts)},
                )
            for expert in local_experts:
                if gpu == source_gpu:
                    response_ends.append(request_arrival)
                    continue
                response_wire = self.packet_format.wire_bytes(
                    payload_bytes, 1, addressing="dynamic"
                )
                start, end = self.up[gpu].reserve(
                    request_arrival, response_wire, traffic_class="response"
                )
                self._event(
                    "Combine", "switch/reduce-partial", self.up[gpu].name,
                    start, end, response_wire, token_id,
                    {"expert": expert, "destination_gpu": source_gpu},
                )
                response_ends.append(end)
                buffered += payload_bytes
                self.reduction_buffer_peak_bytes = max(
                    self.reduction_buffer_peak_bytes, buffered
                )
                if buffered > self.hardware.reduction_buffer_bytes:
                    self.reduction_evictions += 1
                    buffered = payload_bytes

        reduce_ready = max(response_ends or [req_end])
        result_wire = self.packet_format.wire_bytes(
            payload_bytes, 1, addressing="dynamic"
        )
        if any(gpu != source_gpu for gpu in groups):
            start, end = self.down[source_gpu].reserve(
                reduce_ready, result_wire, traffic_class="response"
            )
            self._event(
                "Combine", "switch/reduced-result",
                self.down[source_gpu].name, start, end, result_wire,
                token_id, {"contributors": len(contributors)},
            )
        else:
            end = reduce_ready
        self.reduction_operations += 1
        return {
            "completion_us": end,
            "groups": groups,
            "contributors": len(contributors),
        }

    @property
    def makespan_us(self):
        resources = self.up + self.down
        return max((resource.makespan_us for resource in resources), default=0.0)

    def stats(self):
        resources = [resource.stats() for resource in self.up + self.down]
        up_bytes = sum(resource.bytes for resource in self.up)
        down_bytes = sum(resource.bytes for resource in self.down)
        return {
            "topology": "fully_connected_fat_tree",
            "logical_gpus": self.hardware.logical_gpus,
            "switch_count": self.hardware.switch_count,
            "ports_per_switch": self.hardware.ports_per_switch,
            "up_bytes": up_bytes,
            "down_bytes": down_bytes,
            "total_wire_bytes": up_bytes + down_bytes,
            "queue_wait_us": sum(item["queue_wait_us"] for item in resources),
            "makespan_us": self.makespan_us,
            "multicast_replications": self.multicast_replications,
            "reduction_operations": self.reduction_operations,
            "reduction_buffer_peak_bytes": self.reduction_buffer_peak_bytes,
            "reduction_evictions": self.reduction_evictions,
            "resources": resources,
        }
