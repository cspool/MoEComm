// Native Accel-Sim LSU runtime for DySHARP dymultimem instructions.

#include "dysharp_tracker.hpp"
#include "dysharp_switch.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <map>
#include <memory>
#include <vector>

#include "abstract_hardware_model.h"

namespace {

using dysharp::AlgebraicLayoutManager;
using dysharp::MultimemQueue;
using dysharp::PersistentTask;
using dysharp::PersistentTaskScheduler;
using dysharp::TokenTracker;

class NativeDySharpRuntime {
 public:
  NativeDySharpRuntime()
      : switch_extension_(64 * 1024), al_manager_(512), multimemq_(32),
        scheduler_(8, 58, 58, 8), task_id_(0), persistent_tasks_(0),
        instructions_(0),
        stores_(0), loads_(0), targets_(0), request_flits_(0),
        response_flits_(0), last_cycle_(0), last_virtual_address_(0) {}

  void Issue(const warp_inst_t &inst, unsigned long long cycle) {
    if(!inst.is_dysharp()) return;
    ++instructions_;
    if(!multimemq_.TryEnqueue(instructions_,
                              inst.get_dysharp_targets().size()))
      throw std::runtime_error("32-entry MultimemQ is full");
    last_cycle_ = std::max(last_cycle_, cycle);
    const std::vector<uint16_t> &targets = inst.get_dysharp_targets();
    targets_ += targets.size();
    const uint32_t logical_gpus = inst.get_dysharp_logical_gpus();
    const uint32_t total_experts = inst.get_dysharp_total_experts();
    const uint32_t experts_per_gpu =
        (total_experts + logical_gpus - 1) / logical_gpus;
    const uint64_t algebraic_index =
        inst.get_dysharp_multimem_addr() /
        std::max<size_t>(1, inst.get_dysharp_payload_bytes());

    DySharpPacketHeader header;
    header.multimem_addr = inst.get_dysharp_multimem_addr();
    header.stage = inst.is_dysharp_combine()
                       ? DySharpPacketHeader::COMBINE
                       : DySharpPacketHeader::DISPATCH;
    header.targets = targets;
    DySharpSwitchExtension::PortTargets ports =
        switch_extension_.RouteAndTrim(header, experts_per_gpu);

    const uint64_t payload_flits =
        (inst.get_dysharp_payload_bytes() + 15) / 16;
    const uint64_t header_flits = 1 + (targets.size() + 7) / 8;
    if(!inst.is_dysharp_combine()) {
      ++stores_;
      RunTask(PersistentTask::DISPATCH, true);
      request_flits_ += payload_flits + header_flits;
      for(DySharpSwitchExtension::PortTargets::const_iterator port =
              ports.begin();
          port != ports.end(); ++port) {
        request_flits_ += payload_flits + 1 +
                          (port->second.size() + 7) / 8;
        for(std::vector<uint16_t>::const_iterator target =
                port->second.begin();
            target != port->second.end(); ++target) {
          const dysharp::ALTranslation translation = al_manager_.Translate(
              static_cast<uint32_t>(port->first), *target, algebraic_index,
              true);
          last_virtual_address_ = al_manager_.ResolveVirtualAddress(
              translation, inst.get_dysharp_multimem_addr(), 0, 0x80000000,
              inst.get_dysharp_payload_bytes());
        }
      }

      TokenTracker &tracker = Tracker(static_cast<unsigned>(targets.size()));
      for(std::vector<uint16_t>::const_iterator target = targets.begin();
          target != targets.end(); ++target) {
        TokenTracker::TileKey key =
            tracker.RegisterDispatch(*target, algebraic_index);
        if(tracker.Gemm1Ready(key)) {
          RunTask(PersistentTask::GEMM1, true);
          tracker.CompleteGemm1(key);
          RunTask(PersistentTask::GEMM2, tracker.Gemm2Ready(key));
          tracker.CompleteGemm2(key);
          tracker.NotifyOutput(algebraic_index);
        }
      }
    } else {
      ++loads_;
      TokenTracker &tracker = Tracker(static_cast<unsigned>(targets.size()));
      if(!tracker.CombineReady(algebraic_index)) {
        throw std::logic_error(
            "dymultimem.ld_reduce issued before OR reached topk");
      }
      RunTask(PersistentTask::COMBINE, true);
      request_flits_ += 1 + header_flits;
      std::vector<float> reduced;
      for(DySharpSwitchExtension::PortTargets::const_iterator port =
              ports.begin();
          port != ports.end(); ++port) {
        for(std::vector<uint16_t>::const_iterator target =
                port->second.begin();
            target != port->second.end(); ++target) {
          const dysharp::ALTranslation translation = al_manager_.Translate(
              static_cast<uint32_t>(port->first), *target, algebraic_index,
              false);
          last_virtual_address_ = al_manager_.ResolveVirtualAddress(
              translation, inst.get_dysharp_multimem_addr(), 0, 0x90000000,
              inst.get_dysharp_payload_bytes());
          const bool complete = switch_extension_.Accumulate(
              algebraic_index, static_cast<unsigned>(targets.size()),
              std::vector<float>(1, 0.0f), &reduced);
          response_flits_ += payload_flits + 1;
          if(complete) response_flits_ += payload_flits + 1;
        }
      }
    }
    multimemq_.Complete(instructions_);
  }

  void Dump() const {
    std::cout << "DYSHARP_NATIVE_INSTRUCTIONS = " << instructions_ << "\n"
              << "DYSHARP_NATIVE_STORES = " << stores_ << "\n"
              << "DYSHARP_NATIVE_LOAD_REDUCES = " << loads_ << "\n"
              << "DYSHARP_NATIVE_TARGETS = " << targets_ << "\n"
              << "DYSHARP_NATIVE_REQUEST_FLITS = " << request_flits_ << "\n"
              << "DYSHARP_NATIVE_RESPONSE_FLITS = " << response_flits_ << "\n"
              << "DYSHARP_NATIVE_AL_MAPPINGS = "
              << al_manager_.MappingCount() << "\n"
              << "DYSHARP_NATIVE_AL_TLB_HITS = " << al_manager_.TlbHits()
              << "\n"
              << "DYSHARP_NATIVE_AL_TLB_MISSES = " << al_manager_.TlbMisses()
              << "\n"
              << "DYSHARP_NATIVE_LAST_CYCLE = " << last_cycle_ << "\n";
    std::cout << "DYSHARP_NATIVE_PERSISTENT_TASKS = " << persistent_tasks_
              << "\n"
              << "DYSHARP_NATIVE_MULTIMEMQ_MAX = "
              << multimemq_.MaxOccupancy() << "\n"
              << "DYSHARP_NATIVE_TARGET_FETCHES = "
              << multimemq_.TargetFetches() << "\n"
              << "DYSHARP_NATIVE_LAST_VADDR = " << last_virtual_address_
              << "\n";
  }

 private:
  TokenTracker &Tracker(unsigned topk) {
    std::map<unsigned, std::unique_ptr<TokenTracker> >::iterator found =
        trackers_.find(topk);
    if(found == trackers_.end()) {
      found = trackers_
                  .insert(std::make_pair(
                      topk, std::unique_ptr<TokenTracker>(
                                new TokenTracker(topk, 1, 128, 1024, 1024))))
                  .first;
    }
    return *found->second;
  }

  void RunTask(PersistentTask::Stage stage, bool ready) {
    PersistentTask task = {++task_id_, stage, ready};
    if(!scheduler_.Issue(task)) {
      throw std::logic_error("persistent task failed readiness/resource gate");
    }
    ++persistent_tasks_;
    scheduler_.Complete(stage);
  }

  DySharpSwitchExtension switch_extension_;
  AlgebraicLayoutManager al_manager_;
  MultimemQueue multimemq_;
  PersistentTaskScheduler scheduler_;
  uint64_t task_id_;
  uint64_t persistent_tasks_;
  std::map<unsigned, std::unique_ptr<TokenTracker> > trackers_;
  uint64_t instructions_;
  uint64_t stores_;
  uint64_t loads_;
  uint64_t targets_;
  uint64_t request_flits_;
  uint64_t response_flits_;
  unsigned long long last_cycle_;
  uint64_t last_virtual_address_;
};

NativeDySharpRuntime &Runtime() {
  static NativeDySharpRuntime *runtime = new NativeDySharpRuntime();
  return *runtime;
}

void DumpRuntime() { Runtime().Dump(); }

struct RegisterDump {
  RegisterDump() { std::atexit(DumpRuntime); }
};
RegisterDump register_dump;

}  // namespace

void dysharp_accelsim_issue(const warp_inst_t &inst,
                            unsigned long long cycle) {
  Runtime().Issue(inst, cycle);
}
