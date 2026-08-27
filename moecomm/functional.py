"""Functional DySHARP simulator with a unified packet/kernel timeline."""

import heapq
import math

from .addressing import DynamicAddressManager
from .config import HardwareConfig, SIMULATION_MARKER
from .network import SwitchFabric
from .packet import COMBINE, DISPATCH, DynamicPacket, PacketFormat
from .routing import route_tokens
from .tracker import TokenTracker


class LanePool(object):
    """Persistent-TB task lanes assigned to one logical SM group."""

    def __init__(self, name, lanes):
        self.name = str(name)
        self.ready = [(0.0, lane) for lane in range(max(1, int(lanes)))]
        heapq.heapify(self.ready)
        self.events = []

    def schedule(self, earliest_us, duration_us, stage, tile_key):
        lane_ready, lane = heapq.heappop(self.ready)
        start = max(float(earliest_us), lane_ready)
        end = start + float(duration_us)
        heapq.heappush(self.ready, (end, lane))
        event = {
            "stage": stage,
            "operation": "persistent_tb/task",
            "resource": "%s/sm-lane-%d" % (self.name, lane),
            "start_us": start,
            "end_us": end,
            "duration_us": end - start,
            "wire_bytes": 0.0,
            "token_id": None,
            "details": {"tile": list(tile_key), "readiness_gated": True},
        }
        self.events.append(event)
        return start, end


class FunctionalSimulator(object):
    """Execute dynamic addressing and token-centric scheduling end to end."""

    def __init__(self, logical_gpus=4, experts=None, topk=4,
                 num_tokens=128, tile_tokens=16, vector_bytes=128, seed=7):
        self.hardware = HardwareConfig(
            logical_gpus=logical_gpus,
            tile_tokens=tile_tokens,
        )
        self.experts = int(experts or logical_gpus * 2)
        self.topk = int(topk)
        self.num_tokens = int(num_tokens)
        self.vector_bytes = int(vector_bytes)
        self.seed = int(seed)
        if not 0 < self.topk <= self.experts:
            raise ValueError("topk must not exceed the number of experts")
        if self.num_tokens <= 0 or self.vector_bytes <= 0:
            raise ValueError("num_tokens and vector_bytes must be positive")

    @staticmethod
    def _expert_value(token_value, expert_id):
        # A deterministic stand-in for GEMM-1 + activation + GEMM-2.
        return token_value * (1.0 + (int(expert_id) % 17) * 0.03125)

    def run(self):
        packet_format = PacketFormat(self.hardware.flit_bytes)
        network = SwitchFabric(self.hardware)
        managers = [
            DynamicAddressManager(
                gpu, self.vector_bytes,
                tlb_entries=self.hardware.al_tlb_entries,
            )
            for gpu in range(self.hardware.logical_gpus)
        ]
        tracker = TokenTracker(
            self.topk,
            tile_tokens=self.hardware.tile_tokens,
            ts_entries=self.hardware.ts_entries,
            or_entries=self.hardware.or_entries,
            token_bytes=self.vector_bytes,
        )
        assignments = route_tokens(
            self.num_tokens, self.experts, self.topk, seed=self.seed
        )
        dispatch_sms = max(1, self.hardware.sm_count // 16)
        combine_sms = max(1, self.hardware.sm_count // 16)
        compute_sms = max(1, (self.hardware.sm_count - dispatch_sms -
                              combine_sms) // 2)
        dispatch_pool = LanePool("Dispatch", dispatch_sms)
        combine_pool = LanePool("Combine", combine_sms)
        # GEMM-1 and GEMM-2 retain equal nominal partitions, but persistent
        # tasks draw from their combined lane calendar.  This realizes the
        # paper's rule that either group may borrow lanes while the other has
        # no ready TB.
        gemm_shared_pool = LanePool("GEMM-1+GEMM-2", compute_sms * 2)
        token_values = dict(
            (token, (token + 1.0) / 17.0)
            for token in range(self.num_tokens)
        )
        weights = {}
        dispatch_packets = 0

        for token_id in range(self.num_tokens):
            source_gpu = token_id % self.hardware.logical_gpus
            targets = [expert for expert, _ in assignments[token_id]]
            for expert, weight in assignments[token_id]:
                weights[(token_id, expert)] = weight
            address = managers[source_gpu].multimem_address(token_id)
            packet = DynamicPacket(
                address, DISPATCH, targets, self.vector_bytes,
                algebraic_index=token_id, token_id=token_id,
            )
            packet.validate(packet_format)
            _, dispatch_issue_end = dispatch_pool.schedule(
                0.0, 0.002, "Dispatch", (source_gpu, token_id, 0)
            )
            transfer = network.schedule_multicast(
                source_gpu, targets, self.experts, self.vector_bytes,
                earliest_us=dispatch_issue_end, token_id=token_id,
                multimem_address=address,
            )
            for destination_gpu, local_targets in transfer["groups"].items():
                arrival = transfer["destination_completion_us"][destination_gpu]
                for expert in local_targets:
                    translation = managers[destination_gpu].dispatch_store(
                        expert, address, token_values[token_id]
                    )
                    if translation.algebraic_index != token_id:
                        raise AssertionError("algebraic index was not preserved")
                    tracker.register_dispatch(
                        destination_gpu, expert, token_id, arrival
                    )
            dispatch_packets += 1

        tracker.seal_dispatch()

        output_times = {}
        for tile in tracker.gemm1_ready_tiles():
            duration1 = 0.01 + len(tile.token_ids) * 0.002
            _, gemm1_end = gemm_shared_pool.schedule(
                tile.arrival_time_us, duration1, "GEMM-1", tile.key
            )
            tracker.complete_gemm1(tile.key)
            duration2 = 0.01 + len(tile.token_ids) * 0.002
            _, gemm2_end = gemm_shared_pool.schedule(
                gemm1_end, duration2, "GEMM-2", tile.key
            )
            for token_id in tile.token_ids:
                weighted_output = (
                    self._expert_value(token_values[token_id], tile.expert_id) *
                    weights[(token_id, tile.expert_id)]
                )
                managers[tile.gpu_id].store_expert_output(
                    tile.expert_id, token_id, weighted_output
                )
                output_times[(token_id, tile.expert_id)] = gemm2_end
            notified_tokens = tracker.complete_gemm2(
                tile.key, completion_time_us=gemm2_end
            )
            for token_id in notified_tokens:
                tracker.notify_output(token_id, gemm2_end)

        combined = {}
        reference = {}
        combine_packets = 0
        for token_id in range(self.num_tokens):
            if not tracker.combine_ready(token_id):
                raise AssertionError("OR readiness did not reach topk")
            source_gpu = token_id % self.hardware.logical_gpus
            address = managers[source_gpu].multimem_address(token_id)
            targets = [expert for expert, _ in assignments[token_id]]
            packet = DynamicPacket(
                address, COMBINE, targets, self.vector_bytes,
                algebraic_index=token_id, token_id=token_id,
            )
            packet.validate(packet_format)
            partials = []
            for expert in targets:
                gpu = network.expert_gpu(expert, self.experts)
                value, translation = managers[gpu].combine_load(expert, address)
                if translation.algebraic_index != token_id:
                    raise AssertionError("Combine used a different AL mapping")
                partials.append(value)
            earliest = tracker.combine_ready_time(token_id)
            _, combine_issue_end = combine_pool.schedule(
                earliest, 0.002, "Combine", (source_gpu, token_id, 0)
            )
            network.schedule_reduction(
                source_gpu, targets, self.experts, self.vector_bytes,
                earliest_us=combine_issue_end, token_id=token_id,
                multimem_address=address,
            )
            combined[token_id] = sum(partials)
            reference[token_id] = sum(
                self._expert_value(token_values[token_id], expert) * weight
                for expert, weight in assignments[token_id]
            )
            combine_packets += 1

        max_abs_error = max(
            abs(combined[token] - reference[token])
            for token in combined
        )
        if max_abs_error > 1.0e-12:
            raise AssertionError("functional reduction mismatch: %g" % max_abs_error)

        timeline = (
            list(network.events) + dispatch_pool.events +
            gemm_shared_pool.events + combine_pool.events
        )
        timeline.sort(key=lambda event: (
            event["start_us"], event["end_us"], event["resource"]
        ))
        return {
            "marker": SIMULATION_MARKER,
            "mode": "functional_discrete_event",
            "correct": True,
            "max_abs_error": max_abs_error,
            "logical_gpus": self.hardware.logical_gpus,
            "experts": self.experts,
            "topk": self.topk,
            "tokens": self.num_tokens,
            "tile_tokens": self.hardware.tile_tokens,
            "dispatch_instructions": dispatch_packets,
            "combine_instructions": combine_packets,
            "reference_outputs": reference,
            "combined_outputs": combined,
            "address_managers": [manager.stats() for manager in managers],
            "tracker": tracker.stats(),
            "network": network.stats(),
            "sm_partition": {
                "Dispatch": dispatch_sms,
                "GEMM-1": compute_sms,
                "GEMM-2": compute_sms,
                "Combine": combine_sms,
                "gemm_groups_share_idle_capacity": True,
                "persistent_tb_megakernel": True,
            },
            "timeline": timeline,
        }
