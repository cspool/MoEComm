// Native integration smoke test for the modified Accel-Sim and BookSim2 trees.

#include "dysharp_tracker.hpp"
#include "dysharp_switch.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

int main() {
  // Accel-Sim side issues one dymultimem.st with an algebraic address and a
  // dynamic expert list.
  dysharp::DymultimemInstruction instruction;
  instruction.opcode = dysharp::DymultimemInstruction::ST;
  instruction.multimem_addr = 42 * 128;
  instruction.targets.push_back(2);
  instruction.targets.push_back(4);
  instruction.Validate();

  // The native BookSim2 extension consumes the same fields, selects output
  // ports, and trims each replica.
  DySharpPacketHeader header;
  header.multimem_addr = instruction.multimem_addr;
  header.stage = DySharpPacketHeader::DISPATCH;
  header.targets = instruction.targets;
  DySharpSwitchExtension fabric(64 * 1024);
  DySharpSwitchExtension::PortTargets ports = fabric.RouteAndTrim(header, 2);
  assert(ports.size() == 2);
  assert(ports[1][0] == 2);
  assert(ports[2][0] == 4);

  // Each one-token tile becomes compute-ready. Persistent tasks execute, then
  // OR receives two notifications for token 42.
  dysharp::TokenTracker tracker(2, 1, 128, 1024, 1024);
  dysharp::TokenTracker::TileKey first = tracker.RegisterDispatch(2, 42);
  dysharp::TokenTracker::TileKey second = tracker.RegisterDispatch(4, 42);
  assert(tracker.Gemm1Ready(first));
  assert(tracker.Gemm1Ready(second));
  tracker.CompleteGemm1(first);
  tracker.CompleteGemm1(second);
  tracker.CompleteGemm2(first);
  tracker.CompleteGemm2(second);
  tracker.NotifyOutput(42);
  assert(!tracker.CombineReady(42));
  tracker.NotifyOutput(42);
  assert(tracker.CombineReady(42));

  // GEMM-2 has already applied gate weights. The native switch performs the
  // paper's unweighted reduction and returns one result.
  std::vector<float> result;
  assert(!fabric.Accumulate(42, 2, std::vector<float>(1, 1.25f), &result));
  assert(fabric.Accumulate(42, 2, std::vector<float>(1, 2.25f), &result));
  assert(result.size() == 1);
  assert(std::fabs(result[0] - 3.5f) < 1e-6f);

  std::cout << "JOINT_ACCELSIM_BOOKSIM2_DYSHARP_BRIDGE_PASS\n";
  return 0;
}
