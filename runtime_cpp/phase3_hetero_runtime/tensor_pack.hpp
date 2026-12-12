#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

struct TensorData {
    uint32_t ndim = 0;
    uint32_t shape[4] = {1, 1, 1, 1};
    uint32_t dtype = 0;  // 0 = float32, 1 = int32
    std::vector<float> f32;
    std::vector<int32_t> i32;

    size_t Numel() const {
        size_t n = 1;
        for (uint32_t i = 0; i < ndim; ++i) n *= shape[i];
        return n;
    }
};

class TensorPack {
public:
    bool Load(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return false;

        char magic[4] = {};
        ifs.read(magic, 4);
        if (std::memcmp(magic, "X3WT", 4) != 0) return false;

        uint32_t count = 0;
        ifs.read(reinterpret_cast<char*>(&count), sizeof(count));
        tensors_.clear();

        for (uint32_t i = 0; i < count; ++i) {
            char name_buf[64] = {};
            ifs.read(name_buf, 64);
            std::string name(name_buf);

            TensorData td;
            uint64_t byte_len = 0;
            ifs.read(reinterpret_cast<char*>(&td.ndim), sizeof(td.ndim));
            ifs.read(reinterpret_cast<char*>(td.shape), sizeof(td.shape));
            ifs.read(reinterpret_cast<char*>(&td.dtype), sizeof(td.dtype));
            ifs.read(reinterpret_cast<char*>(&byte_len), sizeof(byte_len));

            if (td.dtype == 0) {
                td.f32.resize(byte_len / sizeof(float));
                ifs.read(reinterpret_cast<char*>(td.f32.data()), static_cast<std::streamsize>(byte_len));
            } else {
                td.i32.resize(byte_len / sizeof(int32_t));
                ifs.read(reinterpret_cast<char*>(td.i32.data()), static_cast<std::streamsize>(byte_len));
            }
            tensors_[name] = std::move(td);
        }
        return static_cast<bool>(ifs);
    }

    const TensorData& Get(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) {
            throw std::runtime_error("Missing tensor in pack: " + name);
        }
        return it->second;
    }

    const float* FloatPtr(const std::string& name) const {
        return Get(name).f32.data();
    }

    const int32_t* IntPtr(const std::string& name) const {
        return Get(name).i32.data();
    }

private:
    std::unordered_map<std::string, TensorData> tensors_;
};
