#include "dysharp_tracker.hpp"

#include <cassert>
#include <iostream>

int main() {
  using namespace dysharp;

  DymultimemInstruction instruction;
  instruction.opcode = DymultimemInstruction::ST;
  instruction.multimem_addr = 0x123400;
  instruction.targets.assign(8, 3);
  instruction.Validate();

  MultimemQueue multimemq(32);
  assert(multimemq.TryEnqueue(1, instruction.targets.size()));
  assert(multimemq.Occupancy() == 1);
  multimemq.Complete(1);
  assert(multimemq.Occupancy() == 0 && multimemq.TargetFetches() == 8);

  AlgebraicLayoutManager al_manager(2);
  ALTranslation first_mapping = al_manager.Translate(1, 3, 42, true);
  assert(first_mapping.allocated && first_mapping.layout_index == 0);
  ALTranslation reused_mapping = al_manager.Translate(1, 3, 42, false);
  assert(reused_mapping.tlb_hit && reused_mapping.layout_index == 0);
  assert(al_manager.ResolveVirtualAddress(reused_mapping, 0x1500, 0x1000,
                                          0x800000, 128) == 0x800000);

  TokenTracker tracker(2, 2, 128, 1024, 1024);
  TokenTracker::TileKey key = tracker.RegisterDispatch(3, 10);
  tracker.RegisterDispatch(3, 11);
  assert(tracker.Gemm1Ready(key));
  tracker.CompleteGemm1(key);
  assert(tracker.Gemm2Ready(key));
  std::vector<uint64_t> tokens = tracker.CompleteGemm2(key);
  assert(tokens.size() == 2);
  tracker.NotifyOutput(10);
  assert(!tracker.CombineReady(10));
  tracker.NotifyOutput(10);
  assert(tracker.CombineReady(10));

  PersistentTaskScheduler scheduler(1, 1, 1, 1);
  PersistentTask first = {1, PersistentTask::GEMM1, true};
  PersistentTask borrowed = {2, PersistentTask::GEMM1, true};
  PersistentTask blocked = {3, PersistentTask::GEMM1, true};
  assert(scheduler.Issue(first));
  assert(scheduler.Issue(borrowed));
  assert(!scheduler.Issue(blocked));
  assert(scheduler.Running(PersistentTask::GEMM1) == 2);
  scheduler.Complete(PersistentTask::GEMM1);
  scheduler.Complete(PersistentTask::GEMM1);

  std::cout << "ACCEL_SIM_DYSHARP_SELFTEST_PASS\n";
  return 0;
}
