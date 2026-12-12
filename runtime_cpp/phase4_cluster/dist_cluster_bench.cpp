#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <arm_neon.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef HAVE_OPENMP
#include <omp.h>
#endif

#include "bpu_subgraph.hpp"
#include "ion_mem_pool.hpp"
#include "neon_ops.hpp"

namespace fs = std::filesystem;

namespace {

inline double NowUs(std::chrono::steady_clock::time_point t0, std::chrono::steady_clock::time_point t1) {
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

void ConfigureSocket(int fd) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
}

int TcpAccept(int port, int& listen_fd_out) {
    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) return -1;
    ConfigureSocket(lfd);

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        perror("bind");
        close(lfd);
        return -1;
    }
    if (listen(lfd, 4) < 0) {
        perror("listen");
        close(lfd);
        return -1;
    }
    listen_fd_out = lfd;
    int cfd = accept(lfd, nullptr, nullptr);
    if (cfd >= 0) ConfigureSocket(cfd);
    return cfd;
}

int TcpConnect(const std::string& ip, int port) {
    for (int attempt = 0; attempt < 30; ++attempt) {
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) return -1;
        ConfigureSocket(fd);

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        inet_pton(AF_INET, ip.c_str(), &addr.sin_addr);

        if (connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
            return fd;
        }
        close(fd);
        usleep(100000);
    }
    return -1;
}

bool SendAll(int fd, const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, p + sent, len - sent, 0);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool RecvAll(int fd, void* data, size_t len) {
    uint8_t* p = static_cast<uint8_t*>(data);
    size_t got = 0;
    while (got < len) {
        ssize_t n = recv(fd, p + got, len - got, 0);
        if (n <= 0) return false;
        got += static_cast<size_t>(n);
    }
    return true;
}

void EnableQuickAck(int fd) {
#ifdef TCP_QUICKACK
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#else
    (void)fd;
#endif
}

enum MsgCmd : uint32_t {
    CMD_PING_ECHO = 1,
    CMD_PP_STEP = 2,
    CMD_TP_EXCHANGE = 3,
    CMD_WARMUP = 4,
    CMD_SHUTDOWN = 99,
};

struct MsgHeader {
    uint32_t cmd;
    uint32_t seq_len;
    uint32_t comp_mode;  // 0=fp32, 1=fp16, 2=int8
    uint32_t payload_bytes;
};

bool SendFrame(int fd, const MsgHeader& hdr, const void* payload, size_t payload_len) {
    if (payload_len == 0) {
        return SendAll(fd, &hdr, sizeof(hdr));
    }
    std::vector<uint8_t> pkt(sizeof(hdr) + payload_len);
    std::memcpy(pkt.data(), &hdr, sizeof(hdr));
    std::memcpy(pkt.data() + sizeof(hdr), payload, payload_len);
    return SendAll(fd, pkt.data(), pkt.size());
}

size_t WireBytes(int L, int D, int comp_mode) {
    if (comp_mode == 0) return static_cast<size_t>(L) * D * sizeof(float);
    if (comp_mode == 1) return static_cast<size_t>(L) * D * sizeof(uint16_t);
    return static_cast<size_t>(L) * (D + sizeof(float));  // int8 + per-token float32 scale
}

void EncodeActivation(const float* src, int L, int D, int comp_mode, std::vector<uint8_t>& wire) {
    size_t n = static_cast<size_t>(L) * D;
    wire.resize(WireBytes(L, D, comp_mode));
    if (comp_mode == 0) {
        std::memcpy(wire.data(), src, n * sizeof(float));
    } else if (comp_mode == 1) {
        __fp16* dst = reinterpret_cast<__fp16*>(wire.data());
        for (size_t i = 0; i < n; ++i) dst[i] = static_cast<__fp16>(src[i]);
    } else {
        float* scales = reinterpret_cast<float*>(wire.data());
        int8_t* qdata = reinterpret_cast<int8_t*>(wire.data() + L * sizeof(float));
        for (int l = 0; l < L; ++l) {
            const float* row = src + l * D;
            float mx = 1e-6f;
            for (int d = 0; d < D; ++d) mx = std::max(mx, std::abs(row[d]));
            float sc = mx / 127.0f;
            scales[l] = sc;
            float inv = 127.0f / mx;
            int8_t* qrow = qdata + l * D;
            for (int d = 0; d < D; ++d) qrow[d] = static_cast<int8_t>(std::nearbyintf(row[d] * inv));
        }
    }
}

void DecodeActivation(const std::vector<uint8_t>& wire, int L, int D, int comp_mode, float* dst, bool add_inplace) {
    size_t n = static_cast<size_t>(L) * D;
    if (comp_mode == 0) {
        const float* src = reinterpret_cast<const float*>(wire.data());
        if (add_inplace) {
            for (size_t i = 0; i < n; ++i) dst[i] += src[i];
        } else {
            std::memcpy(dst, src, n * sizeof(float));
        }
    } else if (comp_mode == 1) {
        const __fp16* src = reinterpret_cast<const __fp16*>(wire.data());
        if (add_inplace) {
            for (size_t i = 0; i < n; ++i) dst[i] += static_cast<float>(src[i]);
        } else {
            for (size_t i = 0; i < n; ++i) dst[i] = static_cast<float>(src[i]);
        }
    } else {
        const float* scales = reinterpret_cast<const float*>(wire.data());
        const int8_t* qdata = reinterpret_cast<const int8_t*>(wire.data() + L * sizeof(float));
        for (int l = 0; l < L; ++l) {
            float sc = scales[l];
            const int8_t* qrow = qdata + l * D;
            float* drow = dst + l * D;
            if (add_inplace) {
                for (int d = 0; d < D; ++d) drow[d] += static_cast<float>(qrow[d]) * sc;
            } else {
                for (int d = 0; d < D; ++d) drow[d] = static_cast<float>(qrow[d]) * sc;
            }
        }
    }
}

struct SmolLayerRuntime {
    int L = 64;
    int D = 576;
    int H = 9;
    int KV_H = 3;
    int head_dim = 64;
    bool is_tp2 = false;

    BpuSubgraph qkv, out, mlp;
    IonMemPool pool;
    IonBuffer in_qkv, out_qkv, in_out, out_out, in_mlp, out_mlp;

    std::vector<float> x_buf, h_buf, out_buf, ctx_buf;
    std::vector<float> q_head, k_head, v_head;
    std::vector<float> gamma1, gamma2;

    bool Init(int seq_len, bool tp2, const std::string& p2_dir, const std::string& p4_dir) {
        L = seq_len;
        is_tp2 = tp2;
        if (tp2) {
            // TP-2: smol_tp2_qkv outputs 480 channels (50% of 960); use H=4, KV_H=1 (256+64+64=384 <= 480)
            H = 4; KV_H = 1;
            std::string ltag = "_L" + std::to_string(L) + "__T3.bin";
            if (!qkv.Load(p4_dir + "/smol_tp2_qkv" + ltag) ||
                !out.Load(p4_dir + "/smol_tp2_out" + ltag) ||
                !mlp.Load(p4_dir + "/smol_tp2_mlp" + ltag)) return false;
        } else {
            H = 9; KV_H = 3;
            if (L == 256) {
                if (!qkv.Load(p4_dir + "/sweep_qkv_D576_L256__T3.bin") ||
                    !out.Load(p4_dir + "/smol_full_out_L256__T3.bin") ||
                    !mlp.Load(p4_dir + "/sweep_swiglu_D576_L256__T3.bin")) return false;
            } else {
                std::string pref = p2_dir + "/L0_L" + std::to_string(L);
                if (!qkv.Load(pref + "_sub0_qkv__T3.bin") ||
                    !out.Load(pref + "_sub1_out__T3.bin") ||
                    !mlp.Load(pref + "_sub2_mlp__T3.bin")) return false;
            }
        }

        if (!pool.AllocBuffer(qkv.InBytes(), in_qkv) || !pool.AllocBuffer(qkv.OutBytes(), out_qkv) ||
            !pool.AllocBuffer(out.InBytes(), in_out) || !pool.AllocBuffer(out.OutBytes(), out_out) ||
            !pool.AllocBuffer(mlp.InBytes(), in_mlp) || !pool.AllocBuffer(mlp.OutBytes(), out_mlp)) {
            return false;
        }

        x_buf.assign(L * D, 0.1f);
        h_buf.assign(L * D, 0.0f);
        out_buf.assign(L * D, 0.0f);
        ctx_buf.assign(L * (is_tp2 ? 288 : D), 0.0f);
        q_head.assign(H * L * head_dim, 0.0f);
        k_head.assign(KV_H * L * head_dim, 0.0f);
        v_head.assign(KV_H * L * head_dim, 0.0f);
        gamma1.assign(D, 1.0f);
        gamma2.assign(D, 1.0f);
        return true;
    }

    bool RunAttnHalf(double& compute_us) {
        auto t0 = std::chrono::steady_clock::now();
        x3neon::RMSNorm_QuantS8_NEON(x_buf.data(), gamma1.data(), in_qkv.Ptr<int8_t>(), L, D, 1e-5f, 1.0f / qkv.InScale0());
        BpuCallTiming bt{};
        if (!qkv.RunZeroCopy(in_qkv, out_qkv, HB_BPU_CORE_ANY, bt)) return false;
        x3neon::DequantS32_To_HeadQKV_NEON(out_qkv.Ptr<int32_t>(), qkv.OutAlignedW(), qkv.OutScales().data(),
                                           q_head.data(), k_head.data(), v_head.data(), L, H, KV_H, head_dim);
        x3neon::ApplyRoPE_InPlace_NEON(q_head.data(), k_head.data(), H, KV_H, L, head_dim, 100000.0f);
        int local_d = H * head_dim;
        if (is_tp2) {
            // smol_tp2_out expects 288 input channels (pad 256 -> 288 safely in in_out buffer)
            std::memset(in_out.Ptr<int8_t>(), 0, in_out.capacity);
            x3neon::Attention_GQA_NEON(q_head.data(), k_head.data(), v_head.data(), nullptr, true,
                                       L, H, KV_H, head_dim, ctx_buf.data(), nullptr, 1.0f, nullptr, false);
            int8_t* dst = in_out.Ptr<int8_t>();
            float inv_q = 1.0f / out.InScale0();
            for (int l = 0; l < L; ++l) {
                for (int d = 0; d < local_d; ++d) {
                    dst[l * 288 + d] = static_cast<int8_t>(std::clamp(std::nearbyintf(ctx_buf[l * local_d + d] * inv_q), -128.0f, 127.0f));
                }
            }
        } else {
            x3neon::Attention_GQA_NEON(q_head.data(), k_head.data(), v_head.data(), nullptr, true,
                                       L, H, KV_H, head_dim, nullptr, nullptr, 1.0f / out.InScale0(), in_out.Ptr<int8_t>(), false);
        }
        if (!out.RunZeroCopy(in_out, out_out, HB_BPU_CORE_ANY, bt)) return false;
        x3neon::DequantS32_Transpose_Add_NEON(out_out.Ptr<int32_t>(), out.OutAlignedW(), out.OutScales().data(),
                                              nullptr, out_buf.data(), L, D);
        auto t1 = std::chrono::steady_clock::now();
        compute_us += NowUs(t0, t1);
        return true;
    }

    bool RunMlpHalf(const float* res_in, double& compute_us) {
        auto t0 = std::chrono::steady_clock::now();
        x3neon::RMSNorm_QuantS8_NEON(res_in, gamma2.data(), in_mlp.Ptr<int8_t>(), L, D, 1e-5f, 1.0f / mlp.InScale0());
        BpuCallTiming bt{};
        if (!mlp.RunZeroCopy(in_mlp, out_mlp, HB_BPU_CORE_ANY, bt)) return false;
        x3neon::DequantS32_Transpose_Add_NEON(out_mlp.Ptr<int32_t>(), mlp.OutAlignedW(), mlp.OutScales().data(),
                                              nullptr, out_buf.data(), L, D);
        auto t1 = std::chrono::steady_clock::now();
        compute_us += NowUs(t0, t1);
        return true;
    }

    bool RunFullLayer(double& compute_us) {
        if (!RunAttnHalf(compute_us)) return false;
        auto ta = std::chrono::steady_clock::now();
        x3neon::Add_FP32_NEON(x_buf.data(), out_buf.data(), h_buf.data(), L * D);
        auto tb = std::chrono::steady_clock::now();
        compute_us += NowUs(ta, tb);
        if (!RunMlpHalf(h_buf.data(), compute_us)) return false;
        auto tc = std::chrono::steady_clock::now();
        x3neon::Add_FP32_NEON(h_buf.data(), out_buf.data(), x_buf.data(), L * D);
        auto td = std::chrono::steady_clock::now();
        compute_us += NowUs(tc, td);
        return true;
    }
};

bool AllReduceTcp(int sock, const float* local_send, float* out_sum, int L, int D, int comp_mode,
                  std::vector<uint8_t>& send_wire, std::vector<uint8_t>& recv_wire) {
    EncodeActivation(local_send, L, D, comp_mode, send_wire);
    recv_wire.resize(send_wire.size());
    bool s_ok = true, r_ok = true;
    std::thread tx([&]() { s_ok = SendAll(sock, send_wire.data(), send_wire.size()); });
    EnableQuickAck(sock);
    r_ok = RecvAll(sock, recv_wire.data(), recv_wire.size());
    tx.join();
    if (!s_ok || !r_ok) return false;
    std::memcpy(out_sum, local_send, static_cast<size_t>(L) * D * sizeof(float));
    DecodeActivation(recv_wire, L, D, comp_mode, out_sum, true);
    return true;
}

int RunServer(int port, const std::string& p2_dir, const std::string& p4_dir) {
    int lfd = -1;
    std::cout << "[Server Node2] Listening on port " << port << "...\n";
    int cfd = TcpAccept(port, lfd);
    if (cfd < 0) return 1;
    std::cout << "[Server Node2] Connected!\n";

    std::unordered_map<int, std::unique_ptr<SmolLayerRuntime>> full_rt, tp_rt;
    auto get_rt = [&](int L, bool tp2) -> SmolLayerRuntime& {
        auto& mp = tp2 ? tp_rt : full_rt;
        auto it = mp.find(L);
        if (it == mp.end()) {
            auto ptr = std::make_unique<SmolLayerRuntime>();
            ptr->Init(L, tp2, p2_dir, p4_dir);
            auto* raw = ptr.get();
            mp.emplace(L, std::move(ptr));
            return *raw;
        }
        return *(it->second);
    };

    std::vector<uint8_t> buf, send_wire, recv_wire;
    const int layers_half = 15;
    const int layers_full = 30;
    const int D = 576;

    while (true) {
        MsgHeader hdr{};
        EnableQuickAck(cfd);
        if (!RecvAll(cfd, &hdr, sizeof(hdr))) break;
        if (hdr.cmd == CMD_SHUTDOWN) break;

        buf.resize(hdr.payload_bytes);
        if (hdr.payload_bytes > 0) {
            EnableQuickAck(cfd);
            if (!RecvAll(cfd, buf.data(), hdr.payload_bytes)) break;
        }

        if (hdr.cmd == CMD_PING_ECHO) {
            if (!SendAll(cfd, buf.data(), buf.size())) break;
        } else if (hdr.cmd == CMD_WARMUP) {
            int Lq = static_cast<int>(hdr.seq_len);
            double dummy_c = 0.0;
            get_rt(Lq, false).RunFullLayer(dummy_c);
            auto& tpr = get_rt(Lq, true);
            tpr.RunAttnHalf(dummy_c);
            tpr.RunMlpHalf(tpr.h_buf.data(), dummy_c);
            uint32_t ack = 0;
            if (!SendAll(cfd, &ack, sizeof(ack))) break;
        } else if (hdr.cmd == CMD_PP_STEP) {
            auto& rt = get_rt(static_cast<int>(hdr.seq_len), false);
            DecodeActivation(buf, rt.L, D, static_cast<int>(hdr.comp_mode), rt.x_buf.data(), false);
            double comp_us = 0.0;
            for (int l = 0; l < layers_half; ++l) rt.RunFullLayer(comp_us);
            uint32_t ack = static_cast<uint32_t>(comp_us);
            if (!SendAll(cfd, &ack, sizeof(ack))) break;
        } else if (hdr.cmd == CMD_TP_EXCHANGE) {
            auto& rt = get_rt(static_cast<int>(hdr.seq_len), true);
            int cm = static_cast<int>(hdr.comp_mode);
            double comp_us = 0.0;
            for (int l = 0; l < layers_full; ++l) {
                rt.RunAttnHalf(comp_us);
                if (!AllReduceTcp(cfd, rt.out_buf.data(), rt.h_buf.data(), rt.L, D, cm, send_wire, recv_wire)) goto done;
                auto ta = std::chrono::steady_clock::now();
                x3neon::Add_FP32_NEON(rt.x_buf.data(), rt.h_buf.data(), rt.h_buf.data(), rt.L * D);
                comp_us += NowUs(ta, std::chrono::steady_clock::now());
                rt.RunMlpHalf(rt.h_buf.data(), comp_us);
                if (!AllReduceTcp(cfd, rt.out_buf.data(), rt.x_buf.data(), rt.L, D, cm, send_wire, recv_wire)) goto done;
                auto tb = std::chrono::steady_clock::now();
                x3neon::Add_FP32_NEON(rt.h_buf.data(), rt.x_buf.data(), rt.x_buf.data(), rt.L * D);
                comp_us += NowUs(tb, std::chrono::steady_clock::now());
            }
            uint32_t ack = static_cast<uint32_t>(comp_us);
            if (!SendAll(cfd, &ack, sizeof(ack))) break;
        }
    }
done:
    close(cfd);
    if (lfd >= 0) close(lfd);
    return 0;
}

int RunClient(const std::string& peer_ip, int port, const std::string& p2_dir, const std::string& p4_dir, const std::string& csv_path) {
    int sock = TcpConnect(peer_ip, port);
    if (sock < 0) {
        std::cerr << "[Client Node1] Failed to connect to " << peer_ip << ":" << port << "\n";
        return 1;
    }

    fs::path cp(csv_path);
    if (cp.has_parent_path()) fs::create_directories(cp.parent_path());
    std::ofstream ofs(csv_path);
    ofs << "exp,seq_len,comp_mode,iters,compute_us,comm_us,total_us,throughput_req_s,speedup_vs_1node\n";

    const int D = 576;
    const std::string comp_names[3] = {"fp32", "fp16", "int8"};

    // 1. TCP Echo Network Microbenchmark
    for (int L : {1, 64, 256}) {
        for (int cm = 0; cm < 3; ++cm) {
            size_t wb = WireBytes(L, D, cm);
            std::vector<uint8_t> payload(wb, 7), rbuf(wb);
            MsgHeader hdr{CMD_PING_ECHO, static_cast<uint32_t>(L), static_cast<uint32_t>(cm), static_cast<uint32_t>(wb)};
            int iters = (L == 1) ? 100 : 40;
            for (int w = 0; w < 5; ++w) {
                SendFrame(sock, hdr, payload.data(), wb);
                EnableQuickAck(sock);
                RecvAll(sock, rbuf.data(), wb);
            }
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) {
                SendFrame(sock, hdr, payload.data(), wb);
                EnableQuickAck(sock);
                RecvAll(sock, rbuf.data(), wb);
            }
            auto t1 = std::chrono::steady_clock::now();
            double one_way_us = NowUs(t0, t1) / (2.0 * iters);
            std::cout << "[Net Echo] L=" << L << " " << comp_names[cm] << " bytes=" << wb << " -> one_way=" << one_way_us << " us\n";
            ofs << "net_one_way," << L << "," << comp_names[cm] << "," << iters << ",0," << one_way_us << "," << one_way_us << ",0,1.0\n";
        }
    }

    // 2. 30-Layer SmolLM2-135M: 1-Node Baseline vs 2-Node Pipeline Parallel vs 2-Node Tensor Parallel
    for (int L : {1, 64, 256}) {
        SmolLayerRuntime full_rt, tp_rt;
        if (!full_rt.Init(L, false, p2_dir, p4_dir) || !tp_rt.Init(L, true, p2_dir, p4_dir)) return 1;
        int iters = (L == 256) ? 3 : ((L == 64) ? 5 : 10);

        // A. 1-Node 30-layer baseline (also warm up Node 2 & local runtimes before timing)
        {
            double dummy_c = 0;
            full_rt.RunFullLayer(dummy_c);
            tp_rt.RunAttnHalf(dummy_c);
            tp_rt.RunMlpHalf(tp_rt.h_buf.data(), dummy_c);
            MsgHeader whdr{CMD_WARMUP, static_cast<uint32_t>(L), 0, 0};
            SendAll(sock, &whdr, sizeof(whdr));
            uint32_t wack = 0;
            EnableQuickAck(sock);
            RecvAll(sock, &wack, sizeof(wack));
            auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) {
                double c = 0;
                for (int l = 0; l < 30; ++l) full_rt.RunFullLayer(c);
            }
            auto t1 = std::chrono::steady_clock::now();
            double tot_us = NowUs(t0, t1) / iters;
            double rps = 1e6 / tot_us;
            std::cout << "[1-Node 30L] L=" << L << " -> tot=" << tot_us << " us (" << rps << " req/s)\n";
            ofs << "single_node_30L," << L << ",none," << iters << "," << tot_us << ",0," << tot_us << "," << rps << ",1.000\n";

            // B. 2-Node PP-2 Single-Request Latency (FP32 / FP16 / INT8)
            std::vector<uint8_t> wire;
            for (int cm = 0; cm < 3; ++cm) {
                double sum_comp = 0.0, sum_tot = 0.0;
                for (int it = 0; it < iters; ++it) {
                    auto ts = std::chrono::steady_clock::now();
                    double c1 = 0.0;
                    for (int l = 0; l < 15; ++l) full_rt.RunFullLayer(c1);
                    EncodeActivation(full_rt.x_buf.data(), L, D, cm, wire);
                    MsgHeader hdr{CMD_PP_STEP, static_cast<uint32_t>(L), static_cast<uint32_t>(cm), static_cast<uint32_t>(wire.size())};
                    SendFrame(sock, hdr, wire.data(), wire.size());
                    uint32_t c2_ack = 0;
                    EnableQuickAck(sock);
                    RecvAll(sock, &c2_ack, sizeof(c2_ack));
                    auto te = std::chrono::steady_clock::now();
                    sum_comp += c1 + static_cast<double>(c2_ack);
                    sum_tot += NowUs(ts, te);
                }
                double pp_tot = sum_tot / iters;
                double pp_comp = sum_comp / iters;
                double pp_comm = std::max(0.0, pp_tot - pp_comp);
                double pp_rps = 1e6 / pp_tot;
                std::cout << "[PP-2 Single L=" << L << " " << comp_names[cm] << "] tot=" << pp_tot
                          << " us (comp=" << pp_comp << ", comm=" << pp_comm << ", vs 1-node=" << tot_us / pp_tot << "x)\n";
                ofs << "pp2_single," << L << "," << comp_names[cm] << "," << iters << ","
                    << pp_comp << "," << pp_comm << "," << pp_tot << "," << pp_rps << "," << (tot_us / pp_tot) << "\n";
            }

            // C. 2-Node PP-2 Micro-Batched Throughput (4 requests pipelined across Stage0@Node1 and Stage1@Node2)
            {
                const int mb = 4;
                int cm = 1;  // fp16
                auto ts = std::chrono::steady_clock::now();
                std::vector<uint8_t> wire_mb;
                double dummy_c = 0.0;
                // Stage 0 emits MB0..MB3 while Stage 1 drains MB0..MB3 concurrently
                std::thread rx_ack([&]() {
                    for (int m = 0; m < mb; ++m) {
                        uint32_t ack = 0;
                        RecvAll(sock, &ack, sizeof(ack));
                    }
                });
                for (int m = 0; m < mb; ++m) {
                    for (int l = 0; l < 15; ++l) full_rt.RunFullLayer(dummy_c);
                    EncodeActivation(full_rt.x_buf.data(), L, D, cm, wire_mb);
                    MsgHeader hdr{CMD_PP_STEP, static_cast<uint32_t>(L), static_cast<uint32_t>(cm), static_cast<uint32_t>(wire_mb.size())};
                    SendFrame(sock, hdr, wire_mb.data(), wire_mb.size());
                }
                rx_ack.join();
                auto te = std::chrono::steady_clock::now();
                double batch_us = NowUs(ts, te);
                double per_req_us = batch_us / mb;
                double pipe_rps = 1e6 / per_req_us;
                double tput_speedup = pipe_rps / rps;
                std::cout << "[PP-2 Pipelined MB=" << mb << " L=" << L << " fp16] wall=" << batch_us
                          << " us -> " << per_req_us << " us/req (" << pipe_rps << " req/s, tput speedup=" << tput_speedup << "x)\n";
                ofs << "pp2_pipelined_mb4," << L << ",fp16," << mb << "," << (tot_us * 0.5) << "," << (per_req_us - tot_us * 0.5)
                    << "," << per_req_us << "," << pipe_rps << "," << tput_speedup << "\n";
            }

            // D. 2-Node Tensor Parallel (TP-2, 30 layers x 2 AllReduce/layer)
            std::vector<uint8_t> send_wire, recv_wire;
            for (int cm = 0; cm < 3; ++cm) {
                double sum_comp = 0.0, sum_tot = 0.0;
                for (int it = 0; it < iters; ++it) {
                    MsgHeader hdr{CMD_TP_EXCHANGE, static_cast<uint32_t>(L), static_cast<uint32_t>(cm), 0};
                    auto ts = std::chrono::steady_clock::now();
                    SendAll(sock, &hdr, sizeof(hdr));
                    double c1 = 0.0;
                    for (int l = 0; l < 30; ++l) {
                        tp_rt.RunAttnHalf(c1);
                        AllReduceTcp(sock, tp_rt.out_buf.data(), tp_rt.h_buf.data(), L, D, cm, send_wire, recv_wire);
                        auto ta = std::chrono::steady_clock::now();
                        x3neon::Add_FP32_NEON(tp_rt.x_buf.data(), tp_rt.h_buf.data(), tp_rt.h_buf.data(), L * D);
                        c1 += NowUs(ta, std::chrono::steady_clock::now());
                        tp_rt.RunMlpHalf(tp_rt.h_buf.data(), c1);
                        AllReduceTcp(sock, tp_rt.out_buf.data(), tp_rt.x_buf.data(), L, D, cm, send_wire, recv_wire);
                        auto tb = std::chrono::steady_clock::now();
                        x3neon::Add_FP32_NEON(tp_rt.h_buf.data(), tp_rt.x_buf.data(), tp_rt.x_buf.data(), L * D);
                        c1 += NowUs(tb, std::chrono::steady_clock::now());
                    }
                    uint32_t c2_ack = 0;
                    RecvAll(sock, &c2_ack, sizeof(c2_ack));
                    auto te = std::chrono::steady_clock::now();
                    sum_comp += c1;
                    sum_tot += NowUs(ts, te);
                }
                double tp_tot = sum_tot / iters;
                double tp_comp = sum_comp / iters;
                double tp_comm = std::max(0.0, tp_tot - tp_comp);
                double tp_rps = 1e6 / tp_tot;
                std::cout << "[TP-2 30L L=" << L << " " << comp_names[cm] << "] tot=" << tp_tot
                          << " us (comp=" << tp_comp << ", comm=" << tp_comm << ", speedup=" << tot_us / tp_tot << "x)\n";
                ofs << "tp2_30L," << L << "," << comp_names[cm] << "," << iters << ","
                    << tp_comp << "," << tp_comm << "," << tp_tot << "," << tp_rps << "," << (tot_us / tp_tot) << "\n";
            }
        }
    }

    MsgHeader bye{CMD_SHUTDOWN, 0, 0, 0};
    SendAll(sock, &bye, sizeof(bye));
    close(sock);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string role = "server";
    std::string peer = "127.0.0.1";  // Override via --peer <NODE2_IP>
    int port = 19000;
    int threads = 4;
    std::string p2_dir = "models/phase2/compiled/smollm2/smooth_a05";
    std::string p4_dir = "models/phase4/bpu_bin";
    std::string csv_path = "bench/results/phase4_cluster.csv";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--role" && i + 1 < argc) role = argv[++i];
        else if (a == "--peer" && i + 1 < argc) peer = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::stoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--p2-dir" && i + 1 < argc) p2_dir = argv[++i];
        else if (a == "--p4-dir" && i + 1 < argc) p4_dir = argv[++i];
        else if (a == "--csv" && i + 1 < argc) csv_path = argv[++i];
    }

#ifdef HAVE_OPENMP
    omp_set_num_threads(threads);
#endif

    if (role == "server") return RunServer(port, p2_dir, p4_dir);
    return RunClient(peer, port, p2_dir, p4_dir, csv_path);
}
