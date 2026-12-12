#pragma once

#include <chrono>
#include <iostream>
#include <string>
#include <vector>

#include "dnn/hb_dnn.h"
#include "ion_mem_pool.hpp"

struct BpuCallTiming {
    double flush_us = 0.0;
    double infer_us = 0.0;
    double invalidate_us = 0.0;
};

class BpuSubgraph {
public:
    ~BpuSubgraph() { Release(); }

    bool Load(const std::string& bin_path) {
        Release();
        const char* files[] = {bin_path.c_str()};
        int ret = hbDNNInitializeFromFiles(&packed_, files, 1);
        if (ret != 0) {
            std::cerr << "[ERROR] Load " << bin_path << " failed: " << ret << "\n";
            return false;
        }
        const char** names = nullptr;
        int cnt = 0;
        ret = hbDNNGetModelNameList(&names, &cnt, packed_);
        if (ret != 0 || cnt <= 0) return false;
        ret = hbDNNGetModelHandle(&dnn_, packed_, names[0]);
        if (ret != 0) return false;

        hbDNNGetInputTensorProperties(&in_prop_, dnn_, 0);
        hbDNNGetOutputTensorProperties(&out_prop_, dnn_, 0);

        if (in_prop_.scale.scaleLen > 0 && in_prop_.scale.scaleData != nullptr) {
            in_scales_.assign(in_prop_.scale.scaleData, in_prop_.scale.scaleData + in_prop_.scale.scaleLen);
        }
        if (out_prop_.scale.scaleLen > 0 && out_prop_.scale.scaleData != nullptr) {
            out_scales_.assign(out_prop_.scale.scaleData, out_prop_.scale.scaleData + out_prop_.scale.scaleLen);
        }
        loaded_ = true;
        return true;
    }

    void Release() {
        if (packed_ != nullptr) {
            hbDNNRelease(packed_);
            packed_ = nullptr;
            dnn_ = nullptr;
        }
        loaded_ = false;
    }

    int32_t InBytes() const { return in_prop_.alignedByteSize; }
    int32_t OutBytes() const { return out_prop_.alignedByteSize; }
    int32_t OutAlignedW() const { return out_prop_.alignedShape.dimensionSize[3]; }
    int32_t OutC() const { return out_prop_.validShape.dimensionSize[1]; }
    float InScale0() const { return in_scales_.empty() ? 1.0f : in_scales_[0]; }
    const std::vector<float>& OutScales() const { return out_scales_; }
    const hbDNNTensorProperties& InProp() const { return in_prop_; }
    const hbDNNTensorProperties& OutProp() const { return out_prop_; }

    bool RunZeroCopy(const IonBuffer& in_buf, IonBuffer& out_buf, int32_t core_id, BpuCallTiming& timing) const {
        hbDNNTensor in_t{};
        hbDNNTensor out_t{};
        in_t.properties = in_prop_;
        out_t.properties = out_prop_;
        in_t.sysMem[0] = in_buf.mem;
        in_t.sysMem[0].memSize = in_prop_.alignedByteSize;
        out_t.sysMem[0] = out_buf.mem;
        out_t.sysMem[0].memSize = out_prop_.alignedByteSize;

        timing.flush_us += IonMemPool::FlushClean(in_buf, in_prop_.alignedByteSize);

        auto t0 = std::chrono::steady_clock::now();
        hbDNNTaskHandle_t task = nullptr;
        hbDNNTensor* out_ptr = &out_t;
        hbDNNInferCtrlParam ctrl;
        HB_DNN_INITIALIZE_INFER_CTRL_PARAM(&ctrl);
        ctrl.bpuCoreId = core_id;

        int ret = hbDNNInfer(&task, &out_ptr, &in_t, dnn_, &ctrl);
        if (ret == 0) {
            ret = hbDNNWaitTaskDone(task, 0);
        }
        if (task != nullptr) {
            hbDNNReleaseTask(task);
        }
        auto t1 = std::chrono::steady_clock::now();
        timing.infer_us += std::chrono::duration<double, std::micro>(t1 - t0).count();

        if (ret != 0) {
            std::cerr << "[ERROR] hbDNNInfer/Wait failed: " << ret << "\n";
            return false;
        }
        timing.invalidate_us += IonMemPool::FlushInvalidate(out_buf, out_prop_.alignedByteSize);
        return true;
    }

private:
    hbPackedDNNHandle_t packed_ = nullptr;
    hbDNNHandle_t dnn_ = nullptr;
    hbDNNTensorProperties in_prop_{};
    hbDNNTensorProperties out_prop_{};
    std::vector<float> in_scales_;
    std::vector<float> out_scales_;
    bool loaded_ = false;
};
