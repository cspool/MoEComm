// MoEComm extension to BookSim2, based on arXiv:2605.05607v1.
// Distributed under BookSim2's BSD license.

#ifndef _DYSHARP_SWITCH_HPP_
#define _DYSHARP_SWITCH_HPP_

#include <cstddef>
#include <map>
#include <stdint.h>
#include <vector>

struct DySharpPacketHeader {
  enum Stage { DISPATCH = 0, COMBINE = 1 };

  uint64_t multimem_addr;
  Stage stage;
  std::vector<uint16_t> targets;

  DySharpPacketHeader() : multimem_addr(0), stage(DISPATCH) {}
  void Validate() const;
  unsigned TargetExtensionFlits() const;
};

class DySharpSwitchExtension {
public:
  typedef std::map<int, std::vector<uint16_t> > PortTargets;

  explicit DySharpSwitchExtension(size_t reduction_buffer_bytes);

  // Implements OutPort = Target / experts_per_gpu and trims each replica.
  PortTargets RouteAndTrim(const DySharpPacketHeader &header,
                           int experts_per_gpu) const;

  // Accumulates an unweighted partial. GEMM-2 applies gate weights before this
  // operation. Returns true and writes result when expected partials arrive.
  bool Accumulate(uint64_t algebraic_index, unsigned expected,
                  const std::vector<float> &partial,
                  std::vector<float> *result);

  size_t ReductionBufferUsed() const;
  size_t ReductionBufferPeak() const;
  unsigned ReductionEvictions() const;

private:
  struct ReductionEntry {
    unsigned expected;
    unsigned arrived;
    std::vector<float> sum;
  };

  size_t _capacity;
  size_t _used;
  size_t _peak;
  unsigned _evictions;
  std::map<uint64_t, ReductionEntry> _reductions;
};

#endif
