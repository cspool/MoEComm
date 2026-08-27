// MoEComm extension to BookSim2, based on arXiv:2605.05607v1.
// Distributed under BookSim2's BSD license.

#include "dysharp_switch.hpp"

#include <algorithm>
#include <stdexcept>

void DySharpPacketHeader::Validate() const {
  if(multimem_addr >= (1ULL << 48)) {
    throw std::invalid_argument("DySHARP multimem address exceeds 48 bits");
  }
  if(targets.size() >= (1U << 15)) {
    throw std::invalid_argument("DySHARP target count exceeds 15 bits");
  }
}

unsigned DySharpPacketHeader::TargetExtensionFlits() const {
  return static_cast<unsigned>((targets.size() + 7) / 8);
}

DySharpSwitchExtension::DySharpSwitchExtension(
    size_t reduction_buffer_bytes)
    : _capacity(reduction_buffer_bytes), _used(0), _peak(0), _evictions(0) {
  if(_capacity == 0) {
    throw std::invalid_argument("reduction buffer must be non-zero");
  }
}

DySharpSwitchExtension::PortTargets
DySharpSwitchExtension::RouteAndTrim(const DySharpPacketHeader &header,
                                     int experts_per_gpu) const {
  header.Validate();
  if(experts_per_gpu <= 0) {
    throw std::invalid_argument("experts_per_gpu must be positive");
  }
  PortTargets ports;
  for(std::vector<uint16_t>::const_iterator target = header.targets.begin();
      target != header.targets.end(); ++target) {
    const int output_port = *target / experts_per_gpu;
    ports[output_port].push_back(*target);
  }
  return ports;
}

bool DySharpSwitchExtension::Accumulate(
    uint64_t algebraic_index, unsigned expected,
    const std::vector<float> &partial, std::vector<float> *result) {
  if(expected == 0 || partial.empty() || result == 0) {
    throw std::invalid_argument("invalid reduction operand");
  }
  std::map<uint64_t, ReductionEntry>::iterator found =
      _reductions.find(algebraic_index);
  if(found == _reductions.end()) {
    const size_t bytes = sizeof(ReductionEntry) +
                         partial.size() * sizeof(float);
    if(bytes > _capacity) {
      ++_evictions;
      return false;
    }
    // Deterministic oldest-key eviction is sufficient for cycle-level buffer
    // pressure accounting; the Python bridge records exact event timing.
    while(_used + bytes > _capacity && !_reductions.empty()) {
      std::map<uint64_t, ReductionEntry>::iterator victim =
          _reductions.begin();
      _used -= sizeof(ReductionEntry) +
               victim->second.sum.size() * sizeof(float);
      _reductions.erase(victim);
      ++_evictions;
    }
    ReductionEntry entry;
    entry.expected = expected;
    entry.arrived = 0;
    entry.sum.assign(partial.size(), 0.0f);
    found = _reductions.insert(
        std::make_pair(algebraic_index, entry)).first;
    _used += bytes;
    _peak = std::max(_peak, _used);
  }
  ReductionEntry &entry = found->second;
  if(entry.expected != expected || entry.sum.size() != partial.size()) {
    throw std::invalid_argument("inconsistent reduction metadata");
  }
  if(entry.arrived >= entry.expected) {
    throw std::logic_error("too many reduction partials");
  }
  for(size_t index = 0; index < partial.size(); ++index) {
    entry.sum[index] += partial[index];
  }
  ++entry.arrived;
  if(entry.arrived != entry.expected) {
    return false;
  }
  *result = entry.sum;
  _used -= sizeof(ReductionEntry) + entry.sum.size() * sizeof(float);
  _reductions.erase(found);
  return true;
}

size_t DySharpSwitchExtension::ReductionBufferUsed() const { return _used; }
size_t DySharpSwitchExtension::ReductionBufferPeak() const { return _peak; }
unsigned DySharpSwitchExtension::ReductionEvictions() const {
  return _evictions;
}
