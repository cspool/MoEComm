#include "dysharp_switch.hpp"

#include <cassert>
#include <cmath>
#include <iostream>

int main() {
  DySharpPacketHeader header;
  header.multimem_addr = 0x123400;
  header.stage = DySharpPacketHeader::DISPATCH;
  header.targets.push_back(2);
  header.targets.push_back(3);
  header.targets.push_back(4);
  header.targets.push_back(7);
  header.Validate();
  assert(header.TargetExtensionFlits() == 1);

  DySharpSwitchExtension extension(64 * 1024);
  DySharpSwitchExtension::PortTargets routes =
      extension.RouteAndTrim(header, 2);
  assert(routes.size() == 3);
  assert(routes[1].size() == 2);
  assert(routes[2].size() == 1);
  assert(routes[3].size() == 1);

  std::vector<float> result;
  assert(!extension.Accumulate(17, 3, std::vector<float>(2, 1.0f),
                               &result));
  assert(!extension.Accumulate(17, 3, std::vector<float>(2, 2.0f),
                               &result));
  assert(extension.Accumulate(17, 3, std::vector<float>(2, 3.0f),
                              &result));
  assert(result.size() == 2);
  assert(std::fabs(result[0] - 6.0f) < 1e-6f);
  assert(std::fabs(result[1] - 6.0f) < 1e-6f);
  assert(extension.ReductionEvictions() == 0);
  assert(extension.ReductionBufferUsed() == 0);

  std::cout << "BOOKSIM2_DYSHARP_SELFTEST_PASS\n";
  return 0;
}
