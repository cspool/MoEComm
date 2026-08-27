// Source-level hook from GPGPU-Sim's LSU into the MoEComm DySHARP runtime.
#ifndef GPGPU_SIM_DYSHARP_RUNTIME_IFACE_H_
#define GPGPU_SIM_DYSHARP_RUNTIME_IFACE_H_

class warp_inst_t;

void dysharp_accelsim_issue(const warp_inst_t &inst,
                            unsigned long long cycle);

#endif
