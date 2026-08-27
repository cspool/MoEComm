"""Algebraic-to-layout mapping and AL-TLB behavior."""

from collections import OrderedDict


class AddressTranslation(object):
    def __init__(self, expert_id, algebraic_index, layout_index,
                 virtual_address, tlb_hit, allocated):
        self.expert_id = int(expert_id)
        self.algebraic_index = int(algebraic_index)
        self.layout_index = int(layout_index)
        self.virtual_address = int(virtual_address)
        self.tlb_hit = bool(tlb_hit)
        self.allocated = bool(allocated)

    def to_dict(self):
        return dict(self.__dict__)


class DynamicAddressManager(object):
    """Per-GPU hardware manager reconstructed from DySHARP section III-D3."""

    def __init__(self, gpu_id, block_size, tlb_entries=512,
                 multimem_base=0x100000000, virtual_base=0x200000000):
        self.gpu_id = int(gpu_id)
        self.block_size = int(block_size)
        self.tlb_entries = int(tlb_entries)
        self.multimem_base = int(multimem_base)
        self.virtual_base = int(virtual_base)
        self.al_table = {}
        self.next_layout = {}
        self.values = {}
        self.al_tlb = OrderedDict()
        self.tlb_hits = 0
        self.tlb_misses = 0
        self.allocations = 0
        if self.block_size <= 0 or self.tlb_entries <= 0:
            raise ValueError("block size and TLB size must be positive")

    def multimem_address(self, algebraic_index, byte_offset=0):
        if not 0 <= int(byte_offset) < self.block_size:
            raise ValueError("byte offset must fall inside the token block")
        return (self.multimem_base + int(algebraic_index) * self.block_size +
                int(byte_offset))

    def algebraic_index(self, multimem_address):
        relative = int(multimem_address) - self.multimem_base
        if relative < 0:
            raise ValueError("multimem address precedes the bound region")
        return relative // self.block_size

    def _touch_tlb(self, key, layout_index):
        if key in self.al_tlb:
            self.al_tlb.pop(key)
        self.al_tlb[key] = int(layout_index)
        while len(self.al_tlb) > self.tlb_entries:
            self.al_tlb.popitem(last=False)

    def translate(self, expert_id, multimem_address, allocate=False):
        expert_id = int(expert_id)
        algebraic_index = self.algebraic_index(multimem_address)
        byte_offset = (int(multimem_address) - self.multimem_base) % self.block_size
        key = (expert_id, algebraic_index)
        allocated = False
        if key in self.al_tlb:
            layout_index = self.al_tlb.pop(key)
            self.al_tlb[key] = layout_index
            self.tlb_hits += 1
            tlb_hit = True
        else:
            self.tlb_misses += 1
            tlb_hit = False
            if key not in self.al_table:
                if not allocate:
                    raise KeyError("no AL mapping for expert=%d AIdx=%d" % key)
                layout_index = self.next_layout.get(expert_id, 0)
                self.next_layout[expert_id] = layout_index + 1
                self.al_table[key] = layout_index
                self.allocations += 1
                allocated = True
            else:
                layout_index = self.al_table[key]
            self._touch_tlb(key, layout_index)
        expert_stride = 1 << 32
        virtual_address = (self.virtual_base + expert_id * expert_stride +
                           layout_index * self.block_size + byte_offset)
        return AddressTranslation(
            expert_id,
            algebraic_index,
            layout_index,
            virtual_address,
            tlb_hit,
            allocated,
        )

    def dispatch_store(self, expert_id, multimem_address, value):
        translation = self.translate(expert_id, multimem_address, allocate=True)
        self.values[(int(expert_id), translation.layout_index)] = value
        return translation

    def store_expert_output(self, expert_id, algebraic_index, value):
        address = self.multimem_address(algebraic_index)
        translation = self.translate(expert_id, address, allocate=False)
        self.values[(int(expert_id), translation.layout_index)] = value
        return translation

    def combine_load(self, expert_id, multimem_address):
        translation = self.translate(expert_id, multimem_address, allocate=False)
        key = (int(expert_id), translation.layout_index)
        if key not in self.values:
            raise KeyError("expert output is not visible at translated address")
        return self.values[key], translation

    @property
    def tlb_hit_rate(self):
        accesses = self.tlb_hits + self.tlb_misses
        return float(self.tlb_hits) / accesses if accesses else 0.0

    def stats(self):
        return {
            "gpu": self.gpu_id,
            "al_entries": len(self.al_table),
            "allocations": self.allocations,
            "tlb_entries_used": len(self.al_tlb),
            "tlb_hits": self.tlb_hits,
            "tlb_misses": self.tlb_misses,
            "tlb_hit_rate": self.tlb_hit_rate,
        }
