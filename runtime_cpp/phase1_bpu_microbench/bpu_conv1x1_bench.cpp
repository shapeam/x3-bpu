#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "dnn/hb_dnn.h"
#include "dnn/hb_sys.h"

namespace fs = std::filesystem;

namespace {

#define CHECK_HB(call, msg)                                                       \
    do {                                                                          \
        int _ret = (call);                                                        \
        if (_ret != 0) {                                                          \
            std::cerr << "[ERROR] " << (msg) << " failed, ret=" << _ret << "\n";  \
            return _ret;                                                          \
        }                                                                         \
    } while (0)

std::string ShapeToString(const hbDNNTensorShape& shape) {
    std::ostringstream oss;
    oss << "[";
    for (int i = 0; i < shape.numDimensions; ++i) {
        if (i > 0) oss << "x";
        oss << shape.dimensionSize[i];
    }
    oss << "]";
    return oss.str();
}

int64_t ElementCount(const hbDNNTensorShape& shape) {
    if (shape.numDimensions <= 0) return 0;
    int64_t total = 1;
    for (int i = 0; i < shape.numDimensions; ++i) {
        total *= static_cast<int64_t>(shape.dimensionSize[i]);
    }
    return total;
}

int32_t TypeElemBytes(int32_t tensor_type) {
    switch (tensor_type) {
        case HB_DNN_TENSOR_TYPE_S8:
        case HB_DNN_TENSOR_TYPE_U8:
            return 1;
        case HB_DNN_TENSOR_TYPE_F16:
        case HB_DNN_TENSOR_TYPE_S16:
        case HB_DNN_TENSOR_TYPE_U16:
            return 2;
        case HB_DNN_TENSOR_TYPE_F32:
        case HB_DNN_TENSOR_TYPE_S32:
        case HB_DNN_TENSOR_TYPE_U32:
            return 4;
        case HB_DNN_TENSOR_TYPE_F64:
        case HB_DNN_TENSOR_TYPE_S64:
        case HB_DNN_TENSOR_TYPE_U64:
            return 8;
        default:
            return 1;
    }
}

std::string LayoutToString(int32_t layout) {
    switch (layout) {
        case HB_DNN_LAYOUT_NHWC: return "NHWC";
        case HB_DNN_LAYOUT_NCHW: return "NCHW";
        case HB_DNN_LAYOUT_NONE: return "NONE";
        default: return "LAYOUT(" + std::to_string(layout) + ")";
    }
}

std::string TypeToString(int32_t ttype) {
    switch (ttype) {
        case HB_DNN_TENSOR_TYPE_S4:  return "S4";
        case HB_DNN_TENSOR_TYPE_U4:  return "U4";
        case HB_DNN_TENSOR_TYPE_S8:  return "S8";
        case HB_DNN_TENSOR_TYPE_U8:  return "U8";
        case HB_DNN_TENSOR_TYPE_F16: return "F16";
        case HB_DNN_TENSOR_TYPE_S16: return "S16";
        case HB_DNN_TENSOR_TYPE_U16: return "U16";
        case HB_DNN_TENSOR_TYPE_F32: return "F32";
        case HB_DNN_TENSOR_TYPE_S32: return "S32";
        case HB_DNN_TENSOR_TYPE_U32: return "U32";
        default: return "TYPE(" + std::to_string(ttype) + ")";
    }
}

struct Stats {
    double mean = 0.0;
    double p50 = 0.0;
    double p90 = 0.0;
    double p99 = 0.0;
    double min_v = 0.0;
};

Stats ComputeStats(std::vector<double> vals) {
    Stats s;
    if (vals.empty()) return s;
    std::sort(vals.begin(), vals.end());
    double sum = std::accumulate(vals.begin(), vals.end(), 0.0);
    s.mean = sum / static_cast<double>(vals.size());
    s.min_v = vals.front();
    auto pct = [&](double q) {
        size_t idx = static_cast<size_t>(q * static_cast<double>(vals.size() - 1));
        return vals[idx];
    };
    s.p50 = pct(0.50);
    s.p90 = pct(0.90);
    s.p99 = pct(0.99);
    return s;
}

void PrintUsage(const char* prog) {
    std::cout << "用法: " << prog << " --model <path.bin> [选项]\n"
              << "选项:\n"
              << "  --model <path>    待测 BPU .bin 模型路径 (必填)\n"
              << "  --warmup <N>      预热次数 (默认 20)\n"
              << "  --iters <N>       正式统计次数 (默认 200)\n"
              << "  --core <any|0|1>  绑定 BPU 核心 (默认 any)\n"
              << "  --csv <path>      追加写入 CSV 结果文件路径\n"
              << "  --info-only       仅打印张量形状与对齐字节信息后退出\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path;
    int warmup = 20;
    int iters = 200;
    std::string core_str = "any";
    std::string csv_path;
    bool info_only = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (arg == "--warmup" && i + 1 < argc) {
            warmup = std::stoi(argv[++i]);
        } else if (arg == "--iters" && i + 1 < argc) {
            iters = std::stoi(argv[++i]);
        } else if (arg == "--core" && i + 1 < argc) {
            core_str = argv[++i];
        } else if (arg == "--csv" && i + 1 < argc) {
            csv_path = argv[++i];
        } else if (arg == "--info-only") {
            info_only = true;
        } else if (arg == "-h" || arg == "--help") {
            PrintUsage(argv[0]);
            return 0;
        } else {
            std::cerr << "未知参数: " << arg << "\n";
            PrintUsage(argv[0]);
            return 1;
        }
    }

    if (model_path.empty()) {
        PrintUsage(argv[0]);
        return 1;
    }

    int32_t core_id = HB_BPU_CORE_ANY;
    if (core_str == "0") {
        core_id = HB_BPU_CORE_0;
    } else if (core_str == "1") {
        core_id = HB_BPU_CORE_1;
    } else if (core_str != "any") {
        std::cerr << "[ERROR] 无效 --core 参数: " << core_str << " (仅支持 any/0/1)\n";
        return 1;
    }

    hbPackedDNNHandle_t packed_dnn_handle = nullptr;
    const char* model_files[] = {model_path.c_str()};
    CHECK_HB(hbDNNInitializeFromFiles(&packed_dnn_handle, model_files, 1),
             "hbDNNInitializeFromFiles");

    const char** model_name_list = nullptr;
    int model_count = 0;
    int ret = hbDNNGetModelNameList(&model_name_list, &model_count, packed_dnn_handle);
    if (ret != 0 || model_count <= 0) {
        std::cerr << "[ERROR] hbDNNGetModelNameList failed, ret=" << ret << "\n";
        hbDNNRelease(packed_dnn_handle);
        return ret ? ret : -1;
    }

    hbDNNHandle_t dnn_handle = nullptr;
    ret = hbDNNGetModelHandle(&dnn_handle, packed_dnn_handle, model_name_list[0]);
    if (ret != 0) {
        std::cerr << "[ERROR] hbDNNGetModelHandle failed, ret=" << ret << "\n";
        hbDNNRelease(packed_dnn_handle);
        return ret;
    }

    int input_count = 0;
    int output_count = 0;
    hbDNNGetInputCount(&input_count, dnn_handle);
    hbDNNGetOutputCount(&output_count, dnn_handle);

    std::string model_stem = fs::path(model_path).stem().string();
    std::cout << "=== 模型: " << model_stem << " (internal_name=" << model_name_list[0]
              << ", inputs=" << input_count << ", outputs=" << output_count << ") ===\n";

    std::vector<hbDNNTensor> input_tensors(input_count);
    std::vector<hbDNNTensor> output_tensors(output_count);
    int64_t first_in_valid_bytes = 0;
    int64_t first_in_aligned_bytes = 0;
    int64_t first_out_aligned_bytes = 0;
    std::string first_in_valid_shape;
    std::string first_in_aligned_shape;
    std::string first_in_layout;

    for (int i = 0; i < input_count; ++i) {
        hbDNNTensorProperties& prop = input_tensors[i].properties;
        hbDNNGetInputTensorProperties(&prop, dnn_handle, i);
        int64_t valid_bytes = ElementCount(prop.validShape) * TypeElemBytes(prop.tensorType);
        if (i == 0) {
            first_in_valid_bytes = valid_bytes;
            first_in_aligned_bytes = prop.alignedByteSize;
            first_in_valid_shape = ShapeToString(prop.validShape);
            first_in_aligned_shape = ShapeToString(prop.alignedShape);
            first_in_layout = LayoutToString(prop.tensorLayout);
        }
        std::cout << "  [Input " << i << "] layout=" << LayoutToString(prop.tensorLayout)
                  << " type=" << TypeToString(prop.tensorType)
                  << " validShape=" << ShapeToString(prop.validShape)
                  << " alignedShape=" << ShapeToString(prop.alignedShape)
                  << " validBytes~" << valid_bytes
                  << " alignedByteSize=" << prop.alignedByteSize << "\n";
    }

    for (int i = 0; i < output_count; ++i) {
        hbDNNTensorProperties& prop = output_tensors[i].properties;
        hbDNNGetOutputTensorProperties(&prop, dnn_handle, i);
        int64_t valid_bytes = ElementCount(prop.validShape) * TypeElemBytes(prop.tensorType);
        if (i == 0) {
            first_out_aligned_bytes = prop.alignedByteSize;
        }
        std::cout << "  [Output " << i << "] layout=" << LayoutToString(prop.tensorLayout)
                  << " type=" << TypeToString(prop.tensorType)
                  << " validShape=" << ShapeToString(prop.validShape)
                  << " alignedShape=" << ShapeToString(prop.alignedShape)
                  << " validBytes~" << valid_bytes
                  << " alignedByteSize=" << prop.alignedByteSize << "\n";
    }

    if (info_only) {
        hbDNNRelease(packed_dnn_handle);
        return 0;
    }

    // 预分配 ION Cached 物理连续内存（零拷贝复用）
    for (int i = 0; i < input_count; ++i) {
        int sz = input_tensors[i].properties.alignedByteSize;
        ret = hbSysAllocCachedMem(&input_tensors[i].sysMem[0], sz);
        if (ret != 0) {
            std::cerr << "[ERROR] hbSysAllocCachedMem input[" << i << "] failed: " << ret << "\n";
            for (int k = 0; k < i; ++k) hbSysFreeMem(&input_tensors[k].sysMem[0]);
            hbDNNRelease(packed_dnn_handle);
            return ret;
        }
        std::memset(input_tensors[i].sysMem[0].virAddr, 1, static_cast<size_t>(sz));
    }
    for (int i = 0; i < output_count; ++i) {
        int sz = output_tensors[i].properties.alignedByteSize;
        ret = hbSysAllocCachedMem(&output_tensors[i].sysMem[0], sz);
        if (ret != 0) {
            std::cerr << "[ERROR] hbSysAllocCachedMem output[" << i << "] failed: " << ret << "\n";
            for (int k = 0; k < input_count; ++k) hbSysFreeMem(&input_tensors[k].sysMem[0]);
            for (int k = 0; k < i; ++k) hbSysFreeMem(&output_tensors[k].sysMem[0]);
            hbDNNRelease(packed_dnn_handle);
            return ret;
        }
        std::memset(output_tensors[i].sysMem[0].virAddr, 0, static_cast<size_t>(sz));
    }

    std::vector<double> flush_in_us;
    std::vector<double> bpu_infer_us;
    std::vector<double> inv_out_us;
    std::vector<double> total_us;
    flush_in_us.reserve(iters);
    bpu_infer_us.reserve(iters);
    inv_out_us.reserve(iters);
    total_us.reserve(iters);

    const int total_runs = warmup + iters;
    for (int step = 0; step < total_runs; ++step) {
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < input_count; ++i) {
            hbSysFlushMem(&input_tensors[i].sysMem[0], HB_SYS_MEM_CACHE_CLEAN);
        }
        auto t1 = std::chrono::steady_clock::now();

        hbDNNTaskHandle_t task_handle = nullptr;
        hbDNNTensor* output_ptr = output_tensors.data();
        hbDNNInferCtrlParam infer_ctrl_param;
        HB_DNN_INITIALIZE_INFER_CTRL_PARAM(&infer_ctrl_param);
        infer_ctrl_param.bpuCoreId = core_id;

        ret = hbDNNInfer(&task_handle, &output_ptr, input_tensors.data(), dnn_handle, &infer_ctrl_param);
        if (ret == 0) {
            ret = hbDNNWaitTaskDone(task_handle, 0);
        }
        if (task_handle != nullptr) {
            hbDNNReleaseTask(task_handle);
        }
        if (ret != 0) {
            std::cerr << "[ERROR] BPU 推理失败 step=" << step << " ret=" << ret << "\n";
            break;
        }
        auto t2 = std::chrono::steady_clock::now();

        for (int i = 0; i < output_count; ++i) {
            hbSysFlushMem(&output_tensors[i].sysMem[0], HB_SYS_MEM_CACHE_INVALIDATE);
        }
        auto t3 = std::chrono::steady_clock::now();

        if (step >= warmup) {
            double d_flush = std::chrono::duration<double, std::micro>(t1 - t0).count();
            double d_infer = std::chrono::duration<double, std::micro>(t2 - t1).count();
            double d_inv = std::chrono::duration<double, std::micro>(t3 - t2).count();
            double d_tot = std::chrono::duration<double, std::micro>(t3 - t0).count();
            flush_in_us.push_back(d_flush);
            bpu_infer_us.push_back(d_infer);
            inv_out_us.push_back(d_inv);
            total_us.push_back(d_tot);
        }
    }

    for (int i = 0; i < input_count; ++i) hbSysFreeMem(&input_tensors[i].sysMem[0]);
    for (int i = 0; i < output_count; ++i) hbSysFreeMem(&output_tensors[i].sysMem[0]);
    hbDNNRelease(packed_dnn_handle);

    if (ret != 0 || total_us.empty()) {
        return ret != 0 ? ret : -1;
    }

    Stats st_flush = ComputeStats(flush_in_us);
    Stats st_infer = ComputeStats(bpu_infer_us);
    Stats st_inv = ComputeStats(inv_out_us);
    Stats st_tot = ComputeStats(total_us);

    std::cout << std::fixed << std::setprecision(2)
              << "  [耗时拆解 us | core=" << core_str << ", warmup=" << warmup << ", iters=" << iters << "]\n"
              << "    flush_in       : mean=" << st_flush.mean << " p50=" << st_flush.p50 << "\n"
              << "    bpu_infer      : mean=" << st_infer.mean << " p50=" << st_infer.p50
              << " p90=" << st_infer.p90 << " p99=" << st_infer.p99 << " min=" << st_infer.min_v << "\n"
              << "    invalidate_out : mean=" << st_inv.mean << " p50=" << st_inv.p50 << "\n"
              << "    total_e2e      : mean=" << st_tot.mean << " p50=" << st_tot.p50
              << " p90=" << st_tot.p90 << " p99=" << st_tot.p99 << " min=" << st_tot.min_v << "\n";

    if (!csv_path.empty()) {
        fs::path cp(csv_path);
        if (cp.has_parent_path()) {
            fs::create_directories(cp.parent_path());
        }
        bool need_header = !fs::exists(cp) || fs::file_size(cp) == 0;
        std::ofstream ofs(csv_path, std::ios::app);
        if (!ofs) {
            std::cerr << "[WARN] 无法写入 CSV 文件: " << csv_path << "\n";
        } else {
            if (need_header) {
                ofs << "model,core,iters,in_layout,in_valid_shape,in_aligned_shape,"
                    << "in_valid_bytes,in_aligned_bytes,out_aligned_bytes,"
                    << "flush_in_mean_us,bpu_infer_mean_us,bpu_infer_p50_us,bpu_infer_p99_us,bpu_infer_min_us,"
                    << "inv_out_mean_us,total_mean_us,total_p50_us,total_p90_us,total_p99_us,total_min_us\n";
            }
            ofs << std::fixed << std::setprecision(3)
                << model_stem << "," << core_str << "," << iters << ","
                << first_in_layout << "," << first_in_valid_shape << "," << first_in_aligned_shape << ","
                << first_in_valid_bytes << "," << first_in_aligned_bytes << "," << first_out_aligned_bytes << ","
                << st_flush.mean << "," << st_infer.mean << "," << st_infer.p50 << "," << st_infer.p99 << "," << st_infer.min_v << ","
                << st_inv.mean << "," << st_tot.mean << "," << st_tot.p50 << "," << st_tot.p90 << "," << st_tot.p99 << "," << st_tot.min_v << "\n";
        }
    }

    return 0;
}
