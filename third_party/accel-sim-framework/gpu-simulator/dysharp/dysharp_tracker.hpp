// MoEComm extension to Accel-Sim, based on arXiv:2605.05607v1.
// Distributed under Accel-Sim's BSD license.

#ifndef ACCEL_SIM_DYSHARP_TRACKER_HPP_
#define ACCEL_SIM_DYSHARP_TRACKER_HPP_

#include <cstddef>
#include <cstdint>
#include <map>
#include <list>
#include <stdexcept>
#include <utility>
#include <tuple>
#include <deque>
#include <vector>

namespace dysharp {

struct ALTranslation {
  uint32_t gpu_id;
  uint16_t expert_id;
  uint64_t algebraic_index;
  uint64_t layout_index;
  bool allocated;
  bool tlb_hit;
};

class AlgebraicLayoutManager {
 public:
  explicit AlgebraicLayoutManager(size_t tlb_entries = 512);
  ALTranslation Translate(uint32_t gpu_id, uint16_t expert_id,
                          uint64_t algebraic_index, bool allocate);
  uint64_t ResolveVirtualAddress(const ALTranslation &translation,
                                 uint64_t multimem_addr,
                                 uint64_t multimem_base,
                                 uint64_t virtual_base,
                                 size_t block_size) const;
  size_t MappingCount() const { return _table.size(); }
  uint64_t TlbHits() const { return _tlb_hits; }
  uint64_t TlbMisses() const { return _tlb_misses; }

 private:
  typedef std::tuple<uint32_t, uint16_t, uint64_t> Key;
  typedef std::pair<uint32_t, uint16_t> ExpertKey;
  size_t _tlb_capacity;
  std::map<Key, uint64_t> _table;
  std::map<ExpertKey, uint64_t> _next_layout;
  std::list<Key> _lru;
  std::map<Key, std::pair<uint64_t, std::list<Key>::iterator> > _tlb;
  uint64_t _tlb_hits;
  uint64_t _tlb_misses;
};

class MultimemQueue {
 public:
  explicit MultimemQueue(size_t capacity = 32);
  bool TryEnqueue(uint64_t instruction_id, uint32_t target_count);
  void Complete(uint64_t instruction_id);
  size_t Occupancy() const { return _entries.size(); }
  size_t MaxOccupancy() const { return _max_occupancy; }
  uint64_t TargetFetches() const { return _target_fetches; }

 private:
  struct Entry { uint64_t instruction_id; uint32_t target_count; };
  size_t _capacity;
  size_t _max_occupancy;
  uint64_t _target_fetches;
  std::deque<Entry> _entries;
};

struct DymultimemInstruction {
  enum Opcode { ST, LD_REDUCE };
  Opcode opcode;
  uint64_t multimem_addr;
  std::vector<uint16_t> targets;

  void Validate() const;
};

struct TileStatus {
  bool valid;
  unsigned expert_id;
  unsigned row;
  size_t dacc;
  unsigned tbcnt1;
  unsigned tbcnt2;
  bool gemm1_ready;
  bool gemm1_complete;
  bool gemm2_ready;
  bool gemm2_complete;
  std::vector<uint64_t> token_ids;

  TileStatus();
};

class TokenTracker {
public:
  typedef std::pair<unsigned, unsigned> TileKey;

  TokenTracker(unsigned topk, unsigned tile_tokens, size_t token_bytes,
               size_t ts_capacity, size_t or_capacity);

  TileKey RegisterDispatch(unsigned expert_id, uint64_t token_id);
  void SealDispatch();
  bool Gemm1Ready(const TileKey &key) const;
  void CompleteGemm1(const TileKey &key);
  bool Gemm2Ready(const TileKey &key) const;
  std::vector<uint64_t> CompleteGemm2(const TileKey &key);
  void NotifyOutput(uint64_t token_id);
  bool CombineReady(uint64_t token_id) const;

  size_t TsOffloads() const { return _ts_offloads; }
  size_t OrOffloads() const { return _or_offloads; }
  const TileStatus &Tile(const TileKey &key) const;

private:
  unsigned _topk;
  unsigned _tile_tokens;
  size_t _token_bytes;
  size_t _ts_capacity;
  size_t _or_capacity;
  size_t _ts_offloads;
  size_t _or_offloads;
  std::map<TileKey, TileStatus> _tiles;
  std::map<unsigned, unsigned> _current_row;
  std::map<uint64_t, unsigned> _output_ready;
};

struct PersistentTask {
  enum Stage { DISPATCH, GEMM1, GEMM2, COMBINE };
  uint64_t id;
  Stage stage;
  bool ready;
};

class PersistentTaskScheduler {
public:
  PersistentTaskScheduler(unsigned dispatch_sms, unsigned gemm1_sms,
                          unsigned gemm2_sms, unsigned combine_sms);

  // Returns true when a persistent TB can fetch the task. GEMM groups borrow
  // the peer partition only when that peer has spare capacity.
  bool Issue(const PersistentTask &task);
  void Complete(PersistentTask::Stage stage);
  unsigned Running(PersistentTask::Stage stage) const;

private:
  unsigned _capacity[4];
  unsigned _running[4];
  unsigned _borrowed_by_gemm1;
  unsigned _borrowed_by_gemm2;
};

}  // namespace dysharp

#endif
