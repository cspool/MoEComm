// MoEComm extension to Accel-Sim, based on arXiv:2605.05607v1.
// Distributed under Accel-Sim's BSD license.

#include "dysharp_tracker.hpp"

#include <algorithm>

namespace dysharp {

MultimemQueue::MultimemQueue(size_t capacity)
    : _capacity(capacity), _max_occupancy(0), _target_fetches(0) {
  if(capacity == 0) throw std::invalid_argument("MultimemQ capacity is zero");
}

bool MultimemQueue::TryEnqueue(uint64_t instruction_id,
                               uint32_t target_count) {
  if(_entries.size() == _capacity) return false;
  if(target_count == 0 || target_count >= (1U << 15))
    throw std::invalid_argument("invalid MultimemQ target count");
  _entries.push_back({instruction_id, target_count});
  _target_fetches += target_count;
  _max_occupancy = std::max(_max_occupancy, _entries.size());
  return true;
}

void MultimemQueue::Complete(uint64_t instruction_id) {
  for(std::deque<Entry>::iterator entry = _entries.begin();
      entry != _entries.end(); ++entry) {
    if(entry->instruction_id == instruction_id) {
      _entries.erase(entry);
      return;
    }
  }
  throw std::out_of_range("unknown MultimemQ instruction");
}

AlgebraicLayoutManager::AlgebraicLayoutManager(size_t tlb_entries)
    : _tlb_capacity(tlb_entries), _tlb_hits(0), _tlb_misses(0) {
  if(tlb_entries == 0) {
    throw std::invalid_argument("AL-TLB capacity must be positive");
  }
}

ALTranslation AlgebraicLayoutManager::Translate(
    uint32_t gpu_id, uint16_t expert_id, uint64_t algebraic_index,
    bool allocate) {
  Key key(gpu_id, expert_id, algebraic_index);
  std::map<Key, std::pair<uint64_t, std::list<Key>::iterator> >::iterator hit =
      _tlb.find(key);
  if(hit != _tlb.end()) {
    ++_tlb_hits;
    _lru.erase(hit->second.second);
    _lru.push_back(key);
    hit->second.second = --_lru.end();
    ALTranslation translation = {gpu_id, expert_id, algebraic_index,
                                 hit->second.first, false, true};
    return translation;
  }

  ++_tlb_misses;
  bool allocated = false;
  std::map<Key, uint64_t>::iterator table_entry = _table.find(key);
  if(table_entry == _table.end()) {
    if(!allocate) {
      throw std::out_of_range("Combine accessed missing AL mapping");
    }
    ExpertKey expert_key(gpu_id, expert_id);
    uint64_t layout_index = _next_layout[expert_key]++;
    table_entry = _table.insert(std::make_pair(key, layout_index)).first;
    allocated = true;
  }
  if(_tlb.size() == _tlb_capacity) {
    const Key victim = _lru.front();
    _lru.pop_front();
    _tlb.erase(victim);
  }
  _lru.push_back(key);
  _tlb[key] = std::make_pair(table_entry->second, --_lru.end());
  ALTranslation translation = {gpu_id, expert_id, algebraic_index,
                               table_entry->second, allocated, false};
  return translation;
}

uint64_t AlgebraicLayoutManager::ResolveVirtualAddress(
    const ALTranslation &translation, uint64_t multimem_addr,
    uint64_t multimem_base, uint64_t virtual_base, size_t block_size) const {
  if(block_size == 0 || multimem_addr < multimem_base)
    throw std::invalid_argument("invalid MV translation region");
  const uint64_t byte_offset = (multimem_addr - multimem_base) % block_size;
  return virtual_base + translation.layout_index * block_size + byte_offset;
}

void DymultimemInstruction::Validate() const {
  if(multimem_addr >= (1ULL << 48)) {
    throw std::invalid_argument("multimem address exceeds 48 bits");
  }
  if(targets.size() >= (1U << 15)) {
    throw std::invalid_argument("target count exceeds 15 bits");
  }
}

TileStatus::TileStatus()
    : valid(false), expert_id(0), row(0), dacc(0), tbcnt1(0), tbcnt2(0),
      gemm1_ready(false), gemm1_complete(false), gemm2_ready(false),
      gemm2_complete(false) {}

TokenTracker::TokenTracker(unsigned topk, unsigned tile_tokens,
                           size_t token_bytes, size_t ts_capacity,
                           size_t or_capacity)
    : _topk(topk), _tile_tokens(tile_tokens), _token_bytes(token_bytes),
      _ts_capacity(ts_capacity), _or_capacity(or_capacity), _ts_offloads(0),
      _or_offloads(0) {
  if(topk == 0 || tile_tokens == 0 || token_bytes == 0 || ts_capacity == 0 ||
     or_capacity == 0) {
    throw std::invalid_argument("DySHARP tracker dimensions must be positive");
  }
}

TokenTracker::TileKey TokenTracker::RegisterDispatch(unsigned expert_id,
                                                      uint64_t token_id) {
  unsigned row = _current_row[expert_id];
  TileKey key(expert_id, row);
  TileStatus &tile = _tiles[key];
  if(!tile.valid) {
    tile.valid = true;
    tile.expert_id = expert_id;
    tile.row = row;
    if(_tiles.size() > _ts_capacity) ++_ts_offloads;
  }
  if(tile.token_ids.size() == _tile_tokens) {
    row = ++_current_row[expert_id];
    key = TileKey(expert_id, row);
    TileStatus &next = _tiles[key];
    next.valid = true;
    next.expert_id = expert_id;
    next.row = row;
    if(_tiles.size() > _ts_capacity) ++_ts_offloads;
  }
  TileStatus &active = _tiles[key];
  if(std::find(active.token_ids.begin(), active.token_ids.end(), token_id) !=
     active.token_ids.end()) {
    throw std::logic_error("duplicate Dispatch arrival");
  }
  active.token_ids.push_back(token_id);
  active.dacc += _token_bytes;
  if(active.token_ids.size() == _tile_tokens) active.gemm1_ready = true;
  return key;
}

void TokenTracker::SealDispatch() {
  for(std::map<TileKey, TileStatus>::iterator tile = _tiles.begin();
      tile != _tiles.end(); ++tile) {
    if(!tile->second.token_ids.empty()) tile->second.gemm1_ready = true;
  }
}

const TileStatus &TokenTracker::Tile(const TileKey &key) const {
  std::map<TileKey, TileStatus>::const_iterator found = _tiles.find(key);
  if(found == _tiles.end()) throw std::out_of_range("unknown TS entry");
  return found->second;
}

bool TokenTracker::Gemm1Ready(const TileKey &key) const {
  return Tile(key).gemm1_ready && !Tile(key).gemm1_complete;
}

void TokenTracker::CompleteGemm1(const TileKey &key) {
  TileStatus &tile = _tiles.at(key);
  if(!tile.gemm1_ready) throw std::logic_error("GEMM-1 issued too early");
  ++tile.tbcnt1;
  tile.gemm1_complete = true;
  tile.gemm2_ready = true;
}

bool TokenTracker::Gemm2Ready(const TileKey &key) const {
  return Tile(key).gemm2_ready && !Tile(key).gemm2_complete;
}

std::vector<uint64_t> TokenTracker::CompleteGemm2(const TileKey &key) {
  TileStatus &tile = _tiles.at(key);
  if(!tile.gemm2_ready) throw std::logic_error("GEMM-2 issued too early");
  ++tile.tbcnt2;
  tile.gemm2_complete = true;
  return tile.token_ids;
}

void TokenTracker::NotifyOutput(uint64_t token_id) {
  if(_output_ready.find(token_id) == _output_ready.end() &&
     _output_ready.size() >= _or_capacity) {
    ++_or_offloads;
  }
  unsigned &ready = _output_ready[token_id];
  if(ready >= _topk) throw std::logic_error("too many OR notifications");
  ++ready;
}

bool TokenTracker::CombineReady(uint64_t token_id) const {
  std::map<uint64_t, unsigned>::const_iterator found =
      _output_ready.find(token_id);
  return found != _output_ready.end() && found->second == _topk;
}

PersistentTaskScheduler::PersistentTaskScheduler(
    unsigned dispatch_sms, unsigned gemm1_sms, unsigned gemm2_sms,
    unsigned combine_sms)
    : _borrowed_by_gemm1(0), _borrowed_by_gemm2(0) {
  _capacity[0] = dispatch_sms;
  _capacity[1] = gemm1_sms;
  _capacity[2] = gemm2_sms;
  _capacity[3] = combine_sms;
  std::fill(_running, _running + 4, 0);
  if(dispatch_sms == 0 || gemm1_sms == 0 || gemm2_sms == 0 ||
     combine_sms == 0) {
    throw std::invalid_argument("all SM partitions must be non-zero");
  }
}

bool PersistentTaskScheduler::Issue(const PersistentTask &task) {
  if(!task.ready) return false;
  const unsigned stage = static_cast<unsigned>(task.stage);
  if(_running[stage] < _capacity[stage]) {
    ++_running[stage];
    return true;
  }
  if(task.stage == PersistentTask::GEMM1 &&
     _running[2] + _borrowed_by_gemm1 < _capacity[2]) {
    ++_running[stage];
    ++_borrowed_by_gemm1;
    return true;
  }
  if(task.stage == PersistentTask::GEMM2 &&
     _running[1] + _borrowed_by_gemm2 < _capacity[1]) {
    ++_running[stage];
    ++_borrowed_by_gemm2;
    return true;
  }
  return false;
}

void PersistentTaskScheduler::Complete(PersistentTask::Stage stage) {
  const unsigned index = static_cast<unsigned>(stage);
  if(_running[index] == 0) throw std::logic_error("no running task");
  if(stage == PersistentTask::GEMM1 &&
     _running[index] > _capacity[index]) {
    --_borrowed_by_gemm1;
  } else if(stage == PersistentTask::GEMM2 &&
            _running[index] > _capacity[index]) {
    --_borrowed_by_gemm2;
  }
  --_running[index];
}

unsigned PersistentTaskScheduler::Running(PersistentTask::Stage stage) const {
  return _running[static_cast<unsigned>(stage)];
}

}  // namespace dysharp
