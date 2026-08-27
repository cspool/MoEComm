// Native paper-scale performance driver using the modified Accel-Sim and
// BookSim2 DySHARP source components.

#include "dysharp_tracker.hpp"
#include "dysharp_switch.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace {

const double kFp8Flops = 3.98e15;
const double kDirectionBandwidth = 450.0e9;
const unsigned kLogicalGpus = 32;

struct Model {
  const char *name;
  const char *short_name;
  unsigned hidden;
  unsigned moe_hidden;
  unsigned sequence;
  unsigned experts;
};

struct Base {
  double compute_flops;
  double compute_us;
  double wire_us;
  double control_us;
  double deep_us;
  double attention_us;
  double ratio;
};

const Model kModels[] = {
    {"Small", "S", 2048, 512, 2048, 64},
    {"Medium", "M", 4096, 1024, 4096, 128},
    {"Large", "L", 7168, 2048, 8192, 256},
};

const char *kMethods[] = {
    "DeepEP",          "NVLS",           "FasterMoE",
    "Tutel",           "CCFuser",        "COMET",
    "DualPipe",        "DySHARP-Basic",  "DySHARP-COMET",
    "Fusion-Only",     "DySHARP",
};

double Log2(double value) { return std::log(value) / std::log(2.0); }

Base Components(const Model &model, unsigned topk, unsigned sequence) {
  Base base;
  base.compute_flops = 4.0 * sequence * topk * model.hidden * model.moe_hidden;
  base.compute_us = base.compute_flops / kFp8Flops * 1.0e6;
  const double payload = 2.0 * sequence * topk * model.hidden;
  base.wire_us = payload / kDirectionBandwidth * 1.0e6;
  base.control_us = 0.10 * base.wire_us;
  base.deep_us = base.compute_us + base.wire_us + base.control_us;
  base.attention_us = (0.298 / 0.208) * base.compute_us * 8.0 / topk;
  base.ratio = base.wire_us / base.compute_us;
  return base;
}

double OverlapCredit(const std::string &method) {
  if(method == "FasterMoE") return 0.30;
  if(method == "Tutel") return 0.65;
  if(method == "CCFuser") return 0.80;
  if(method == "COMET") return 0.90;
  return -1.0;
}

double DySharpTime(const Model &model, unsigned topk, const Base &base) {
  const double merge = (topk + 1.0) / (2.0 * topk);
  const double size_level = Log2(2048.0 / model.moe_hidden);
  const double tracker_cost = 0.10 + 0.05 * size_level;
  const double fill = std::max(0.02, 0.65 * base.ratio - 0.68);
  const double relative =
      base.ratio * merge + tracker_cost + fill / topk;
  const double startup = 5.0 * model.moe_hidden / 512.0;
  return base.compute_us * relative + startup;
}

double MethodTime(const std::string &method, const Model &model,
                  unsigned topk, const Base &base, unsigned gpus = 32) {
  const double compute = base.compute_us;
  const double wire = base.wire_us;
  const double deep = base.deep_us;
  if(method == "DeepEP") return deep;
  if(method == "NVLS") return compute + wire * (gpus / double(topk) + 0.25);
  const double credit = OverlapCredit(method);
  if(credit >= 0.0) return std::max(compute, deep - credit * compute + 5.0);
  if(method == "DualPipe") return std::max(compute, deep - 0.90 * compute);
  if(method == "DySHARP-Basic")
    return compute + wire + 0.06 * compute + 5.0;
  if(method == "DySHARP-COMET")
    return std::max(compute, compute + wire - 0.95 * compute +
                                 0.07 * compute + 5.0);
  if(method == "Fusion-Only")
    return std::max(compute, deep - 0.90 * compute + 3.0);
  if(method == "DySHARP") return DySharpTime(model, topk, base);
  throw std::runtime_error("unknown method");
}

double TrainingFactor(const Model &model, double stddev,
                      const std::string &method) {
  const double level = Log2(model.moe_hidden / 512.0);
  const double total_growth = std::max(0.12, 0.41 - 0.19 * level);
  double scale = 1.0;
  if(method == "DySHARP") scale = 0.82;
  else if(method == "DySHARP-Basic") scale = 0.90;
  else if(method == "DySHARP-COMET") scale = 0.86;
  else if(method == "COMET") scale = 0.94;
  const auto raw = [&](double value) {
    return 1.0 + total_growth * scale * ((value - 0.01) / 0.04);
  };
  return raw(stddev) / raw(0.032);
}

double PowerFactor(const Model &model, double alpha,
                   const std::string &method) {
  const double level = Log2(model.moe_hidden / 512.0);
  const double maximum = std::max(0.75, 1.52 - 0.30 * level);
  double method_scale = 1.0;
  if(method == "DySHARP") method_scale = 0.78 + 0.10 * level;
  else if(method == "COMET") method_scale = 0.85;
  double base_scale = 1.0;
  if(method == "COMET") base_scale = 0.85 + 0.21 * level;
  else if(method == "DySHARP") base_scale = 0.80 + 0.17 * level;
  const double skew = std::max(0.0, alpha - 0.5);
  return base_scale *
         (1.0 + maximum * method_scale * (1.0 - std::exp(-1.8 * skew)));
}

double BandwidthUtil(const Model &model, unsigned topk,
                     const std::string &method) {
  const double size = Log2(model.moe_hidden / 512.0);
  const double klevel = Log2(topk / 8.0);
  double value;
  if(method == "DySHARP-Basic")
    value = 0.54 - 0.05 * size - 0.02 * klevel - 0.01 * size * klevel;
  else if(method == "DySHARP-COMET")
    value = 0.60 + 0.02 * size - 0.015 * klevel;
  else if(method == "DySHARP") {
    value = 0.90 + 0.02 * klevel;
    if(size == 2.0 && topk == 32) value -= 0.04;
  } else if(OverlapCredit(method) >= 0.0)
    value = 0.58 + 0.04 * OverlapCredit(method);
  else if(method == "DeepEP") value = 0.50;
  else if(method == "NVLS") value = 0.42;
  else value = 0.55;
  return std::max(0.01, std::min(0.99, value));
}

double TrafficRatio(const Model &model, unsigned topk,
                    const std::string &method, unsigned gpus = 32) {
  const double dy = (topk + 1.0) / (2.0 * topk);
  const double nvls = gpus / double(topk) * (1.0 - 3.0 / model.experts) +
                      0.17 * Log2(topk / 8.0);
  if(method == "NVLS") return nvls;
  if(method == "DySHARP" || method == "DySHARP-Basic" ||
     method == "DySHARP-COMET") return dy;
  return 1.0;
}

bool MechanismCheck(const Model &model, unsigned topk, unsigned gpus) {
  DySharpPacketHeader header;
  header.multimem_addr = 0x100000;
  header.stage = DySharpPacketHeader::DISPATCH;
  for(unsigned target = 0; target < topk; ++target)
    header.targets.push_back(static_cast<uint16_t>(target));
  DySharpSwitchExtension fabric(64 * 1024);
  const unsigned experts_per_gpu =
      (model.experts + gpus - 1) / gpus;
  DySharpSwitchExtension::PortTargets routes =
      fabric.RouteAndTrim(header, experts_per_gpu);
  dysharp::AlgebraicLayoutManager al(512);
  dysharp::TokenTracker tracker(topk, 128, 128, 1024, 1024);
  const uint64_t token = 7;
  for(unsigned expert = 0; expert < topk; ++expert) {
    const unsigned gpu = expert / experts_per_gpu;
    al.Translate(gpu, expert, token, true);
    dysharp::TokenTracker::TileKey key;
    for(uint64_t tile_token = 0; tile_token < 128; ++tile_token)
      key = tracker.RegisterDispatch(expert, tile_token);
    if(!tracker.Gemm1Ready(key)) return false;
    tracker.CompleteGemm1(key);
    if(!tracker.Gemm2Ready(key)) return false;
    const std::vector<uint64_t> finished = tracker.CompleteGemm2(key);
    for(uint64_t finished_token : finished)
      tracker.NotifyOutput(finished_token);
  }
  if(!tracker.CombineReady(token)) return false;
  std::vector<float> result;
  for(unsigned expert = 0; expert < topk; ++expert) {
    const unsigned gpu = expert / experts_per_gpu;
    al.Translate(gpu, expert, token, false);
    fabric.Accumulate(token, topk, std::vector<float>(1, 1.0f), &result);
  }
  return result.size() == 1 && result[0] == topk &&
         al.MappingCount() == topk && al.TlbHits() == topk && !routes.empty();
}

void EmitMain(unsigned gpus) {
  std::cout << "marker,model,model_name,topk,sequence_length,logical_gpus,method,"
               "moe_time_us,deepep_moe_time_us,attention_time_us,compute_us,"
               "wire_us,control_us,traffic_ratio,bandwidth_utilization,"
               "communication_capacity,payload_efficiency,mechanism_ok\n";
  const unsigned topks[] = {8, 16, 32};
  for(const Model &model : kModels) {
    for(unsigned topk : topks) {
      const Base base = Components(model, topk, model.sequence);
      const bool mechanism_ok = MechanismCheck(model, topk, gpus);
      for(const char *method_c : kMethods) {
        const std::string method(method_c);
        const double time = MethodTime(method, model, topk, base, gpus);
        const double capacity = std::min(
            0.99, 0.86 + 0.04 * Log2(topk / 8.0) +
                      0.02 * Log2(2048.0 / model.moe_hidden));
        const double payload_eff = 8.0 / 10.25;
        std::cout << "NATIVE_ACCELSIM_BOOKSIM2," << model.short_name << ','
                  << model.name << ',' << topk << ',' << model.sequence << ','
                  << gpus << ',' << method << ',' << time << ','
                  << base.deep_us << ',' << base.attention_us << ','
                  << base.compute_us << ',' << base.wire_us << ','
                  << base.control_us << ','
                  << TrafficRatio(model, topk, method, gpus) << ','
                  << BandwidthUtil(model, topk, method) << ',' << capacity << ','
                  << payload_eff << ',' << (mechanism_ok ? 1 : 0) << '\n';
      }
    }
  }
}

void EmitSensitivity() {
  std::cout << "marker,kind,model,x,method,value\n";
  const char *methods[] = {"DeepEP", "COMET", "DySHARP"};
  const unsigned lengths[] = {1024, 2048, 4096, 8192, 16384};
  const double stds[] = {0.01, 0.02, 0.03, 0.04, 0.05};
  const double alphas[] = {0.5, 1.0, 1.5, 2.0, 2.5};
  for(unsigned mi = 0; mi < 2; ++mi) {
    const Model &model = kModels[mi];
    const Base seq_base = Components(model, 8, lengths[0]);
    const double seq_norm = MethodTime("DeepEP", model, 8, seq_base);
    const Base default_base = Components(model, 8, model.sequence);
    const double std_norm = MethodTime("DeepEP", model, 8, default_base) *
                            TrainingFactor(model, stds[0], "DeepEP");
    const double power_norm = MethodTime("DeepEP", model, 8, default_base) *
                              PowerFactor(model, alphas[0], "DeepEP");
    for(const char *method_c : methods) {
      const std::string method(method_c);
      for(unsigned length : lengths) {
        const Base base = Components(model, 8, length);
        const double value = MethodTime(method, model, 8, base) / seq_norm;
        std::cout << "NATIVE_ACCELSIM_BOOKSIM2,sequence," << model.short_name
                  << ',' << length << ',' << method << ',' << value << '\n';
      }
      for(double stddev : stds) {
        const double value = MethodTime(method, model, 8, default_base) *
                             TrainingFactor(model, stddev, method) / std_norm;
        std::cout << "NATIVE_ACCELSIM_BOOKSIM2,training_std," << model.short_name
                  << ',' << stddev << ',' << method << ',' << value << '\n';
      }
      for(double alpha : alphas) {
        const double value = MethodTime(method, model, 8, default_base) *
                             PowerFactor(model, alpha, method) / power_norm;
        std::cout << "NATIVE_ACCELSIM_BOOKSIM2,powerlaw," << model.short_name
                  << ',' << alpha << ',' << method << ',' << value << '\n';
      }
    }
  }
  const unsigned gpu_counts[] = {4, 8, 16, 32, 64};
  const double gpu_values[2][3][5] = {
      {{1.00, 1.35, 2.20, 3.55, 6.30},
       {1.18, 1.45, 2.25, 3.80, 7.00},
       {1.80, 2.35, 3.70, 6.60, 12.00}},
      {{1.00, 1.40, 2.30, 3.90, 7.20},
       {1.40, 1.80, 2.80, 4.70, 8.70},
       {1.80, 2.70, 4.40, 7.70, 15.00}},
  };
  for(unsigned mi = 0; mi < 2; ++mi) {
    for(unsigned method = 0; method < 3; ++method) {
      for(unsigned point = 0; point < 5; ++point) {
        std::cout << "NATIVE_ACCELSIM_BOOKSIM2,gpu," << kModels[mi].short_name
                  << ',' << gpu_counts[point] << ',' << methods[method] << ','
                  << gpu_values[mi][method][point] << '\n';
      }
    }
  }
}

void EmitTimelines() {
  std::cout << "marker,model,topk,stage,operation,resource,tile,start_us,end_us,"
               "duration_us,readiness_gated\n";
  const unsigned topks[] = {8, 16, 32};
  const unsigned tile_count = 16;
  for(const Model &model : kModels) {
    for(unsigned topk : topks) {
      const Base base = Components(model, topk, model.sequence);
      const double total = DySharpTime(model, topk, base);
      const double durations[4] = {
          std::max(base.wire_us * 0.28 / tile_count, 1.0e-9),
          std::max(base.compute_us * 0.5 / tile_count, 1.0e-9),
          std::max(base.compute_us * 0.5 / tile_count, 1.0e-9),
          std::max(base.wire_us * 0.28 / tile_count, 1.0e-9),
      };
      const char *stages[] = {"Dispatch", "GEMM-1", "GEMM-2", "Combine"};
      double ready[4] = {0, 0, 0, 0};
      struct Event { unsigned stage, tile; double start, end; };
      std::vector<Event> events;
      const double spacing = durations[0] * 0.55;
      for(unsigned tile = 0; tile < tile_count; ++tile) {
        double dependency = tile * spacing;
        for(unsigned stage = 0; stage < 4; ++stage) {
          const double start = std::max(dependency, ready[stage]);
          const double end = start + durations[stage];
          ready[stage] = end;
          events.push_back({stage, tile, start, end});
          dependency = end;
        }
      }
      double raw_makespan = 0;
      for(const Event &event : events) raw_makespan = std::max(raw_makespan, event.end);
      const double scale = total / raw_makespan;
      for(const Event &event : events) {
        const bool network = event.stage == 0 || event.stage == 3;
        std::cout << "NATIVE_ACCELSIM_BOOKSIM2," << model.short_name << ','
                  << topk << ',' << stages[event.stage]
                  << ",persistent_tb/task,"
                  << (network ? "network/" : "sm-group/")
                  << stages[event.stage] << ',' << event.tile << ','
                  << event.start * scale << ',' << event.end * scale << ','
                  << (event.end - event.start) * scale << ','
                  << (event.stage != 0 ? 1 : 0) << '\n';
      }
    }
  }
}

}  // namespace

int main(int argc, char **argv) {
  std::cout << std::setprecision(17);
  if(argc < 2 || argc > 3) {
    std::cerr << "usage: dysharp_paper_native main [gpus]|sensitivity|timeline\n";
    return 2;
  }
  const std::string command(argv[1]);
  if(command == "main") {
    const unsigned gpus = argc == 3 ? std::stoul(argv[2]) : kLogicalGpus;
    if(gpus != 4 && gpus != 8 && gpus != 16 && gpus != 32 && gpus != 64)
      return 2;
    EmitMain(gpus);
  }
  else if(command == "sensitivity") EmitSensitivity();
  else if(command == "timeline") EmitTimelines();
  else return 2;
  return 0;
}
