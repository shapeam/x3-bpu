#pragma once

#include <chrono>
#include <cstdint>
#include <iostream>
#include <vector>

#include "dnn/hb_sys.h"

struct IonBuffer {
    hbSysMem mem{};
    size_t capacity = 0;
    bool allocated = false;

    template <typename T>
    T* Ptr() {
        return reinterpret_cast<T*>(mem.virAddr);
    }

    template <typename T>
    const T* Ptr() const {
        return reinterpret_cast<const T*>(mem.virAddr);
    }
};

class IonMemPool {
public:
    ~IonMemPool() { ReleaseAll(); }

    bool AllocBuffer(size_t bytes, IonBuffer& out) {
        int ret = hbSysAllocCachedMem(&out.mem, static_cast<int32_t>(bytes));
        if (ret != 0) {
            std::cerr << "[ERROR] hbSysAllocCachedMem(" << bytes << ") failed: " << ret << "\n";
            return false;
        }
        out.capacity = bytes;
        out.allocated = true;
        owned_.push_back(out.mem);
        return true;
    }

    static double FlushClean(const IonBuffer& buf, int32_t active_bytes) {
        hbSysMem view = buf.mem;
        view.memSize = active_bytes;
        auto t0 = std::chrono::steady_clock::now();
        hbSysFlushMem(&view, HB_SYS_MEM_CACHE_CLEAN);
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count();
    }

    static double FlushInvalidate(const IonBuffer& buf, int32_t active_bytes) {
        hbSysMem view = buf.mem;
        view.memSize = active_bytes;
        auto t0 = std::chrono::steady_clock::now();
        hbSysFlushMem(&view, HB_SYS_MEM_CACHE_INVALIDATE);
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count();
    }

    void ReleaseAll() {
        for (auto& m : owned_) {
            hbSysFreeMem(&m);
        }
        owned_.clear();
    }

private:
    std::vector<hbSysMem> owned_;
};
