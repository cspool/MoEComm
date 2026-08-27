"""Paper-derived hardware and workload configuration.

This module stays compatible with Python 3.6 because the supplied simulator
container exposes that interpreter.
"""

import math


class ModelConfig(object):
    def __init__(self, name, short_name, hidden_size, moe_hidden_size,
                 attention_heads, sequence_length, experts):
        self.name = str(name)
        self.short_name = str(short_name)
        self.hidden_size = int(hidden_size)
        self.moe_hidden_size = int(moe_hidden_size)
        self.attention_heads = int(attention_heads)
        self.sequence_length = int(sequence_length)
        self.experts = int(experts)
        self.validate()

    def validate(self):
        values = (
            self.hidden_size,
            self.moe_hidden_size,
            self.attention_heads,
            self.sequence_length,
            self.experts,
        )
        if any(value <= 0 for value in values):
            raise ValueError("model dimensions must all be positive")

    def to_dict(self):
        return {
            "name": self.name,
            "short_name": self.short_name,
            "hidden_size": self.hidden_size,
            "moe_hidden_size": self.moe_hidden_size,
            "attention_heads": self.attention_heads,
            "sequence_length": self.sequence_length,
            "experts": self.experts,
        }


MODELS = {
    "S": ModelConfig("Small", "S", 2048, 512, 32, 2048, 64),
    "M": ModelConfig("Medium", "M", 4096, 1024, 64, 4096, 128),
    "L": ModelConfig("Large", "L", 7168, 2048, 128, 8192, 256),
}


def get_model(name):
    key = str(name).strip().upper()
    aliases = {"SMALL": "S", "MEDIUM": "M", "LARGE": "L"}
    key = aliases.get(key, key)
    if key not in MODELS:
        raise KeyError("unknown model %r; choose S, M, or L" % name)
    original = MODELS[key]
    return ModelConfig(**original.to_dict())


class HardwareConfig(object):
    """GH200 NVL32-like configuration from DySHARP section V-A.

    The paper calls 900 GB/s bidirectional bandwidth.  Each direction is
    therefore modeled as an independent 450 GB/s resource.
    """

    def __init__(self, logical_gpus=32, sm_count=132,
                 fp8_peak_tflops=3980.0, nvlink_bidirectional_gbps=900.0,
                 link_latency_ns=250.0, round_trip_ns=1000.0,
                 flit_bytes=16, virtual_channels=16,
                 request_virtual_channels=8, vc_depth_flits=256,
                 reduction_buffer_bytes=64 * 1024,
                 multimem_queue_entries=32, al_tlb_entries=512,
                 ts_entries=1024, or_entries=1024,
                 tile_tokens=128):
        self.logical_gpus = int(logical_gpus)
        self.sm_count = int(sm_count)
        self.fp8_peak_tflops = float(fp8_peak_tflops)
        self.nvlink_bidirectional_gbps = float(nvlink_bidirectional_gbps)
        self.link_latency_ns = float(link_latency_ns)
        self.round_trip_ns = float(round_trip_ns)
        self.flit_bytes = int(flit_bytes)
        self.virtual_channels = int(virtual_channels)
        self.request_virtual_channels = int(request_virtual_channels)
        self.vc_depth_flits = int(vc_depth_flits)
        self.reduction_buffer_bytes = int(reduction_buffer_bytes)
        self.multimem_queue_entries = int(multimem_queue_entries)
        self.al_tlb_entries = int(al_tlb_entries)
        self.ts_entries = int(ts_entries)
        self.or_entries = int(or_entries)
        self.tile_tokens = int(tile_tokens)
        self.validate()

    def validate(self):
        if self.logical_gpus not in (4, 8, 16, 32, 64):
            raise ValueError("logical_gpus must be one of 4, 8, 16, 32, 64")
        if self.virtual_channels != 16:
            raise ValueError("paper configuration requires sixteen VCs")
        if self.request_virtual_channels != 8:
            raise ValueError("paper configuration requires eight request VCs")
        if self.vc_depth_flits <= 0 or self.flit_bytes <= 0:
            raise ValueError("flit and VC dimensions must be positive")
        if self.tile_tokens <= 0:
            raise ValueError("tile_tokens must be positive")

    @property
    def direction_bandwidth_bytes_per_second(self):
        return self.nvlink_bidirectional_gbps * 1.0e9 / 2.0

    @property
    def fp8_peak_flops(self):
        return self.fp8_peak_tflops * 1.0e12

    @property
    def switch_count(self):
        # NVL32 uses nine switches; the paper's hypothetical 64-GPU extension
        # doubles this number while retaining eighteen links per GPU.
        return 18 if self.logical_gpus == 64 else 9

    @property
    def ports_per_switch(self):
        return 64 if self.logical_gpus == 64 else 32

    def experts_per_gpu(self, experts):
        return int(math.ceil(float(experts) / self.logical_gpus))

    def to_dict(self):
        return {
            "logical_gpus": self.logical_gpus,
            "sm_count": self.sm_count,
            "fp8_peak_tflops": self.fp8_peak_tflops,
            "nvlink_bidirectional_gbps": self.nvlink_bidirectional_gbps,
            "direction_bandwidth_gbps": (
                self.direction_bandwidth_bytes_per_second / 1.0e9
            ),
            "link_latency_ns": self.link_latency_ns,
            "round_trip_ns": self.round_trip_ns,
            "flit_bytes": self.flit_bytes,
            "virtual_channels": self.virtual_channels,
            "request_virtual_channels": self.request_virtual_channels,
            "vc_depth_flits": self.vc_depth_flits,
            "reduction_buffer_bytes": self.reduction_buffer_bytes,
            "multimem_queue_entries": self.multimem_queue_entries,
            "al_tlb_entries": self.al_tlb_entries,
            "ts_entries": self.ts_entries,
            "or_entries": self.or_entries,
            "tile_tokens": self.tile_tokens,
            "switch_count": self.switch_count,
            "ports_per_switch": self.ports_per_switch,
        }


METHODS = (
    "DeepEP",
    "NVLS",
    "FasterMoE",
    "Tutel",
    "CCFuser",
    "COMET",
    "DualPipe",
    "DySHARP-Basic",
    "DySHARP-COMET",
    "Fusion-Only",
    "DySHARP",
)


SIMULATION_MARKER = "SIMULATED_MULTI_GPU"
