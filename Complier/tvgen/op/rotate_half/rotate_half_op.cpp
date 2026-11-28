#include "rotate_half_op.h"

#include <algorithm>
#include <iostream>
#include <stdexcept>

#include "../../iq/iq_id_defs.h"
#include "rotate_half_op_compute_inst.h"
#include "rotate_half_op_rtovr_inst.h"
#include "rotate_half_op_ur_inst.h"

namespace aiacc {
namespace op {

namespace {

// ============================================================================
// v4.18 UR 读/写编码（与 mul_scalar 相同格式）
// ============================================================================

// 17-bit: {smc_id_en[4:0], raddr[7:0], rbank[2:0], re}
uint32_t rh_encode_ur_read_code(const iq::UrCru& cru, int port, uint8_t smc_id_en) {
    if (port < 0 || port >= 4) {
        throw std::out_of_range("rh_encode_ur_read_code: port must be in [0, 3]");
    }
    const uint32_t bank = cru.para_raddr[port].bank & 0x7u;
    const uint32_t addr = cru.para_raddr[port].addr_word & 0xFFu;
    const uint32_t re = cru.para_re[port] ? 1u : 0u;
    return (static_cast<uint32_t>(smc_id_en & 0x1Fu) << 12) |
           (addr << 4) |
           (bank << 1) |
           re;
}

// 33-bit: {smc_id_en[4:0], wbe[15:0], waddr[7:0], wbank[2:0], we}
uint64_t rh_encode_ur_write_code(const iq::UrCru& cru, int port, uint8_t smc_id_en) {
    if (port < 0 || port >= 4) {
        throw std::out_of_range("rh_encode_ur_write_code: port must be in [0, 3]");
    }
    const uint64_t bank = static_cast<uint64_t>(cru.para_waddr[port].bank & 0x7u);
    const uint64_t addr = static_cast<uint64_t>(cru.para_waddr[port].addr_word & 0xFFu);
    const uint64_t we = cru.para_we[port] ? 1u : 0u;
    const uint64_t wbe = static_cast<uint64_t>(cru.para_wbe[port] & 0xFFFFu);
    return (static_cast<uint64_t>(smc_id_en & 0x1Fu) << 28) |
           (wbe << 12) |
           (addr << 4) |
           (bank << 1) |
           we;
}

// ============================================================================
// 时序常量
//
// 曾按 "LOGIC 比 FPMUL 少 3 拍" 把 VOUT0 段 dly 从 mul_scalar 的 6/7 减到 3/4，
// RTL 仿真实测：输出数据整体提前 3 拍（out[s] 采到第 s+3 步的数据），
// 即 LOGIC 有效延迟与 FPMUL 相同，VOUT0 段时序直接沿用 mul_scalar 的 6/7。
// VIN 侧与数据源侧不变（与 FPMUL/LOGIC 无关）。
// ============================================================================
constexpr uint8_t  kRouteDlyVinS     = 1;  // UR_RDATA -> VIN_S（同 mul_scalar）
constexpr uint8_t  kRouteDlyLogicS   = 2;  // VIN_D    -> LOGIC_S（同 mul_scalar FPMUL_S）
// 以下三个值必须一起动：mul_scalar 的 6/7/7 是按 FPMUL 深流水（~6拍）排的；
// LOGIC 流水浅 ~3 拍，结果提前 ~3 拍到达 VOUT0_S。若开门晚于数据到达，
// 前几个结果在路由/桥打开前被冲掉 -> UR 写数据整体右移（RTL 实测 +3 偏移）。
constexpr uint8_t  kRouteDlyVout0S   = 3;  // LOGIC_D  -> VOUT0_S（比 FPMUL 提前 3 拍）
constexpr uint8_t  kVinIqDly         = 1;  // IQ68/69（同 mul_scalar）
constexpr uint8_t  kVoutIqDly        = 4;  // IQ70（比 FPMUL 提前 3 拍）
constexpr uint8_t  kLogicIqDly       = 2;  // LOGIC 控制 IQ（对齐 bitwise_and 的取值）
// UR 写主指令 dly 必须恒为 0（2026-10-26 修复③，板上 1147 实证）：
// smi_iq_iic.v:716-720 的 dly 仅在 r_wr_embed0_inst_cnt==0 时挂接；该计数器
// 实为 7-bit（INSTQ_DEPTH=128 -> $clog2=7）、跨 batch 永不清零、ur-w0 队列
// 每个计算 stage 递增 3（预热/主写/end 三条 embed=0）=> 主写（每 tile 第 2 条）
// 仅在 3t+1≡0 (mod 128) 即 t≡85 (mod 128) 的 tile 被挂接（288 tile case 命中
// t=85/213），写窗口较其余全部 tile 晚 1 拍 => 该 tile 输出整体错位 1 word
// （板上 smc_0 tile85 word0 起全错；RTL 仿真逐位复现，FSDB 实测计数器
// 7f->00 回绕恰好落在 tile85 第 1 条指令取指拍 3774225000ps = 35075000 +
// 85×43990000）。dly=0 与其余 286/288 tile 实测通过的「dly 被丢弃」行为
// 逐位一致（tile0 起主写 dly 就从未被挂接过），同时消除该队列全部挂接时变。
constexpr uint8_t  kUrWdataDly       = 0;
constexpr uint8_t  kLogicLatency     = 1;  // 仅用于 total_cycles 估算
constexpr uint16_t kFpgaPipelineDrain = 8; // 沿用 mul_scalar：VIN×2 + 计算 + VOUT + CRU 级联排空

} // namespace

// ============================================================================
// compile
// ============================================================================
RotateHalfOpInstructions RotateHalfOp::compile(const RotateHalfOpParams& params) {
    if (params.para_total_words == 0 ||
        (params.para_total_words % RH_ROW_WORDS) != 0 ||
        params.para_total_words > 256) {
        throw std::runtime_error(
            "RotateHalf: para_total_words must be a positive multiple of 16 and <= 256");
    }
    if (params.para_input_bank == params.para_mask_bank ||
        params.para_input_bank == params.para_output_bank ||
        params.para_mask_bank == params.para_output_bank) {
        throw std::runtime_error("RotateHalf requires distinct input/mask/output banks");
    }
    if (params.para_smc_id_en > 31) {
        throw std::runtime_error("RotateHalf: smc_id_en must be in [0, 31]");
    }

    RotateHalfOpInstructions result;
    result.para_smc_id_en = params.para_smc_id_en;
    result.para_params = params;
    result.para_total_steps = params.para_total_words;
    result.para_total_elements = params.para_total_words * 8u;  // 8 fp16/word

    // ---- UR 读/写 cru（线性基址）----
    {
        iq::UrCru ur_read_cru;
        rh_gen_ur_read_inst(params, 0, ur_read_cru);
        result.para_ur_read_crus.push_back(ur_read_cru);

        iq::UrCru ur_write_cru;
        rh_gen_ur_write_inst(params, 0, ur_write_cru);
        result.para_ur_write_crus.push_back(ur_write_cru);
    }

    // ---- RtoVR 路由（v4.22 稀疏矩阵合法路径，见 rotate_half_op_constants.h）----
    result.para_rtovr_routes.push_back({RH_RTOVR_OUT_DVR_VIN0_S,   RH_RTOVR_IN_UR_RDATA_0});
    result.para_rtovr_routes.push_back({RH_RTOVR_OUT_DVR_VIN1_S,   RH_RTOVR_IN_UR_RDATA_1});
    result.para_rtovr_routes.push_back({RH_RTOVR_OUT_DVR_LOGIC_S0, RH_RTOVR_IN_DR_VIN0_D});
    result.para_rtovr_routes.push_back({RH_RTOVR_OUT_DVR_LOGIC_S1, RH_RTOVR_IN_DR_VIN1_D});
    result.para_rtovr_routes.push_back({RH_RTOVR_OUT_DVR_VOUT0_S,  RH_RTOVR_IN_DR_LOGIC_D});
    result.para_rtovr_routes.push_back({RH_RTOVR_OUT_UVR_WDATA_0,  RH_RTOVR_IN_DR_VOUT0_D});

    // ---- LOGIC 计算指令（XOR, fp16）----
    iq::LogicalCru logical_cru;
    rh_gen_logical_inst(params, logical_cru);
    result.para_logical_inst = iq::LogicalIq::pack_cru_logical(logical_cru);

    result.para_total_cycles =
        kLogicLatency + (params.para_total_words > 0 ? (params.para_total_words - 1) : 0) * 4u;

    std::cout << "[RotateHalf] compute config:\n"
              << "  Input:  bank=" << static_cast<int>(params.para_input_bank)
              << ", addr=" << static_cast<int>(params.para_input_addr) << "\n"
              << "  Mask:   bank=" << static_cast<int>(params.para_mask_bank)
              << ", addr=" << static_cast<int>(params.para_mask_addr) << "\n"
              << "  Output: bank=" << static_cast<int>(params.para_output_bank)
              << ", addr=" << static_cast<int>(params.para_output_addr) << "\n"
              << "  Words:  " << params.para_total_words
              << " (" << params.rows() << " rows/tile)"
              << ", smc_id_en=" << static_cast<int>(params.para_smc_id_en) << "\n";

    return result;
}

// ============================================================================
// get_iq_files（compute 段；load/store 段由 LSU 层生成）
// ============================================================================
std::vector<IqInstructionFile> RotateHalfOpInstructions::get_iq_files() const {
    std::vector<IqInstructionFile> files;

    constexpr uint32_t BITS_EMBED = 3;
    constexpr uint32_t BITS_EMBED_END = 6;
    constexpr uint32_t BITS_LOOPS = 10;
    constexpr uint32_t BITS_COND = 7;
    constexpr uint32_t BITS_DLY = 3;
    constexpr uint32_t BITS_INC = 4;
    constexpr uint32_t BITS_INC_EMBED = 6;
    constexpr uint32_t MASK_EMBED_END = (1u << BITS_EMBED_END) - 1;
    constexpr uint32_t MASK_LOOPS = (1u << BITS_LOOPS) - 1;
    constexpr uint32_t MASK_COND = (1u << BITS_COND) - 1;
    constexpr uint32_t MASK_DLY = (1u << BITS_DLY) - 1;
    constexpr uint32_t MASK_INC = (1u << BITS_INC) - 1;
    constexpr uint32_t MASK_INC_EMBED = (1u << BITS_INC_EMBED) - 1;

    auto serialize_header_bits = [&](uint8_t vld, uint8_t jump, uint8_t embed,
                                     uint16_t loops, uint8_t cond, uint8_t dly, uint8_t inc,
                                     uint8_t embed_end_bits, uint8_t inc_embed_bits) -> uint64_t {
        uint64_t bits = 0;
        uint32_t pos = 0;
        const uint8_t embed_end = (embed == 0) ? (embed_end_bits & MASK_EMBED_END) : 0u;
        const uint8_t inc_embed = (embed == 0) ? (inc_embed_bits & MASK_INC_EMBED) : 0u;
        bits |= static_cast<uint64_t>(inc_embed & MASK_INC_EMBED) << pos; pos += BITS_INC_EMBED;
        bits |= static_cast<uint64_t>(inc & MASK_INC) << pos; pos += BITS_INC;
        bits |= static_cast<uint64_t>(dly & MASK_DLY) << pos; pos += BITS_DLY;
        bits |= static_cast<uint64_t>(cond & MASK_COND) << pos; pos += BITS_COND;
        bits |= static_cast<uint64_t>(loops & MASK_LOOPS) << pos; pos += BITS_LOOPS;
        bits |= static_cast<uint64_t>(embed_end & MASK_EMBED_END) << pos; pos += BITS_EMBED_END;
        bits |= static_cast<uint64_t>(embed & ((1u << BITS_EMBED) - 1)) << pos; pos += BITS_EMBED;
        bits |= static_cast<uint64_t>(jump & 1u) << pos; pos += 1;
        bits |= static_cast<uint64_t>(vld & 1u) << pos;
        return bits;
    };

    auto serialize_code = [](uint64_t code, uint16_t code_bits) -> std::vector<uint8_t> {
        std::vector<uint8_t> bytes;
        const uint16_t num_bytes = (code_bits + 7) / 8;
        for (int i = num_bytes - 1; i >= 0; --i) {
            bytes.push_back(static_cast<uint8_t>((code >> (i * 8)) & 0xFF));
        }
        return bytes;
    };

    auto make_instruction = [&](uint8_t vld, uint8_t jump, uint8_t embed, uint16_t loops,
                                uint8_t cond, uint8_t dly, int8_t inc,
                                uint8_t embed_end_bits, uint8_t inc_embed_bits,
                                const std::vector<uint8_t>& code_bytes,
                                int code_bits = -1) -> std::vector<uint8_t> {
        if (code_bits > 0 && code_bits <= 23) {
            const uint64_t h = serialize_header_bits(vld, jump, embed, loops, cond, dly,
                                                     static_cast<uint8_t>(inc & 0xF),
                                                     embed_end_bits, inc_embed_bits);
            uint64_t c = 0;
            for (uint8_t b : code_bytes) {
                c = (c << 8) | b;
            }
            if (code_bits < 64) {
                c &= ((1ULL << code_bits) - 1ULL);
            }
            const uint64_t total = (h << code_bits) | c;
            const int total_width = 41 + code_bits;
            const int num_bytes = (total_width + 7) / 8;
            std::vector<uint8_t> ret;
            for (int i = num_bytes - 1; i >= 0; --i) {
                ret.push_back(static_cast<uint8_t>((total >> (i * 8)) & 0xFF));
            }
            return ret;
        }
        throw std::runtime_error("RotateHalf: make_instruction requires code_bits in (0, 23]");
    };

    // UR 写指令序列化（33-bit code -> 74-bit 指令）
    auto serialize_ur_wdata_inst = [&](uint8_t vld, uint8_t jump, uint8_t embed,
                                       uint16_t loops, uint8_t cond, uint8_t dly, uint8_t inc,
                                       uint8_t embed_end_bits, uint8_t inc_embed_bits,
                                       uint64_t code, uint16_t code_bits) -> std::vector<uint8_t> {
        const uint64_t header = serialize_header_bits(vld, jump, embed, loops, cond, dly, inc,
                                                      embed_end_bits, inc_embed_bits);
        const uint64_t code_mask = (code_bits >= 64) ? ~0ULL : ((1ULL << code_bits) - 1ULL);
        const unsigned __int128 inst =
            (static_cast<unsigned __int128>(header) << code_bits) |
            static_cast<unsigned __int128>(code & code_mask);
        const int total_width = 41 + code_bits;
        const int num_bytes = (total_width + 7) / 8;
        std::vector<uint8_t> bytes;
        for (int i = num_bytes - 1; i >= 0; --i) {
            bytes.push_back(static_cast<uint8_t>((inst >> (i * 8)) & 0xFF));
        }
        return bytes;
    };

    auto append_nop_wait = [&](IqInstructionFile& file, uint16_t code_bits, uint32_t cycles) {
        const auto zero_code = serialize_code(0, code_bits);
        while (cycles > 0) {
            const uint32_t chunk = std::min<uint32_t>(cycles, 1024);
            const uint16_t loops = static_cast<uint16_t>(chunk - 1);
            std::vector<uint8_t> nop;
            if (code_bits > 23) {
                nop = serialize_ur_wdata_inst(0, 0, 7, loops, 0, 0, 0, 0, 0, 0, code_bits);
            } else {
                nop = make_instruction(0, 0, 7, loops, 0, 0, 0, 0, 0, zero_code, code_bits);
            }
            file.para_data.insert(file.para_data.end(), nop.begin(), nop.end());
            cycles -= chunk;
        }
    };

    auto append_end = [&](IqInstructionFile& file, uint16_t code_bits, uint8_t dly = 0) {
        const auto zero_code = serialize_code(0, code_bits);
        std::vector<uint8_t> end;
        if (code_bits > 23) {
            end = serialize_ur_wdata_inst(1, 1, 0, 0, 0, dly, 0, 0, 0, 0, code_bits);
        } else {
            end = make_instruction(1, 1, 0, 0, 0, dly, 0, 0, 0, zero_code, code_bits);
        }
        file.para_data.insert(file.para_data.end(), end.begin(), end.end());
    };

    // CRU 级联延迟补偿（同 mul_scalar）：多 SMC 时下游控制要活得足够久；
    // 写窗口不补偿，避免把流水里的陈旧数据写进 UR 尾部。
    const uint16_t cru_delay_comp = (para_smc_id_en > 0) ? static_cast<uint16_t>(para_smc_id_en) : 0u;
    const uint16_t loops_write = (para_total_steps >= 1)
        ? static_cast<uint16_t>(para_total_steps - 1)
        : 0u;
    const uint16_t loops_source = loops_write;
    const uint16_t loops_pipeline = (para_total_steps >= 1)
        ? static_cast<uint16_t>(para_total_steps - 1) + cru_delay_comp + kFpgaPipelineDrain
        : 0u;
    const uint8_t inc_r0 = 1u;
    const uint8_t inc_r1 = 1u;   // mask 表是展开的 256 word，线性递增（与 mul_scalar 的标量固定地址不同）
    const uint8_t inc_w0 = 1u;

    const uint16_t ur_read_code_bits  = 17u;
    const uint16_t ur_write_code_bits = 33u;

    const uint32_t compute_start_delay =
        std::min<uint32_t>(para_params.para_compute_start_delay_insts, 256);

    // ---- UR Read Port 0: input（load 已半区交换）----
    {
        IqInstructionFile file;
        file.para_iq_id = iq::IQ_ID_UR_RDATA_0;
        file.para_iq_name = iq::IQ_NAME_UR_RDATA_0;
        file.para_width_bits = 41 + ur_read_code_bits;

        const uint32_t code = rh_encode_ur_read_code(para_ur_read_crus[0], 0, para_smc_id_en);
        const auto code_bytes = serialize_code(code, ur_read_code_bits);
        append_nop_wait(file, ur_read_code_bits, compute_start_delay);
        auto inst = make_instruction(1, 0, 0, loops_source, 0, 0, inc_r0, 0, 0,
                                     code_bytes, ur_read_code_bits);
        file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
        append_end(file, ur_read_code_bits);
        files.push_back(file);
    }

    // ---- UR Read Port 1: mask 表（线性递增）----
    {
        IqInstructionFile file;
        file.para_iq_id = iq::IQ_ID_UR_RDATA_1;
        file.para_iq_name = iq::IQ_NAME_UR_RDATA_1;
        file.para_width_bits = 41 + ur_read_code_bits;

        const uint32_t code = rh_encode_ur_read_code(para_ur_read_crus[0], 1, para_smc_id_en);
        const auto code_bytes = serialize_code(code, ur_read_code_bits);
        append_nop_wait(file, ur_read_code_bits, compute_start_delay);
        auto inst = make_instruction(1, 0, 0, loops_source, 0, 0, inc_r1, 0, 0,
                                     code_bytes, ur_read_code_bits);
        file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
        append_end(file, ur_read_code_bits);
        files.push_back(file);
    }

    // ---- VIN0/VIN1/VOUT0 物理寄存器控制（IQ68/69/70，v4.22）----
    auto append_vin_vout = [&](uint32_t iq_id, const char* name, uint8_t dly) {
        IqInstructionFile file;
        file.para_iq_id = iq_id;
        file.para_iq_name = name;
        file.para_width_bits = 41 + RH_VIN_VOUT_CODE_BITS;

        const uint8_t control = static_cast<uint8_t>(((para_smc_id_en & 0x1Fu) << 1) | 1u);
        const auto code_bytes = serialize_code(control, RH_VIN_VOUT_CODE_BITS);
        append_nop_wait(file, RH_VIN_VOUT_CODE_BITS, compute_start_delay);
        auto inst = make_instruction(1, 0, 0, loops_pipeline, 0, dly, 0, 0, 0,
                                     code_bytes, RH_VIN_VOUT_CODE_BITS);
        file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
        append_end(file, RH_VIN_VOUT_CODE_BITS);
        files.push_back(std::move(file));
    };

    append_vin_vout(RH_IQ_ID_VIN0, "68_vin0", kVinIqDly);
    append_vin_vout(RH_IQ_ID_VIN1, "69_vin1", kVinIqDly);
    append_vin_vout(RH_IQ_ID_VOUT0, "70_vout0", kVoutIqDly);

    // ---- RtoVR 路由（6 条）----
    for (const auto& route : para_rtovr_routes) {
        const uint8_t target_port = route.first;
        const uint8_t src_id = route.second;

        IqInstructionFile file;
        file.para_iq_id = iq::IQ_ID_RTOVR_BASE + target_port;
        file.para_iq_name = "rtovr-" + std::to_string(target_port);
        file.para_width_bits = 41 + 7;

        const uint8_t route_code = static_cast<uint8_t>((src_id << 1) | 1u);
        const auto code_bytes = serialize_code(route_code, 7);
        append_nop_wait(file, 7, compute_start_delay);
        uint16_t loops = loops_pipeline;
        uint8_t dly = 0;
        if (target_port == RH_RTOVR_OUT_DVR_VIN0_S ||
            target_port == RH_RTOVR_OUT_DVR_VIN1_S) {
            // [2026-10-26 跨 tile 修复] 与 UR_W0 预热同根因：embed=0 主指令的 dly
            // 仅在 r_wr_embed0_inst_cnt==0 时挂接（smi_iq_iic.v:716-720），该计数器
            // 跨 batch 残留 => 第 2 轮起 dly 被静默丢弃 => 路由 vld 窗口尾提前 dly 拍
            // （FSDB 实测 r2 窗口尾精确 -dly：VIN 1 / LOGIC_S 2 / VOUT0_S 3 /
            // UVR_WDATA_0 4）。VIN0_S 窗口尾余量为 0，-1 后漏锁存本 tile 最后一个
            // 数据字 => tile1 word255 = word254 复写（VIN1_S 本 case 因 bank1 尾部
            // 为 0 无可见损伤，真实数据下同样会错）。其余路由余量 >=10 拍不受 -2~-4
            // 影响，故仅折 VIN 路由：dly 折进 loops（窗口尾不变、第 2 轮无可丢 dly）。
            loops = loops_source + kRouteDlyVinS;
            dly = 0;
        } else if (target_port == RH_RTOVR_OUT_DVR_LOGIC_S0 ||
                   target_port == RH_RTOVR_OUT_DVR_LOGIC_S1) {
            dly = kRouteDlyLogicS;
        } else if (target_port == RH_RTOVR_OUT_DVR_VOUT0_S) {
            dly = kRouteDlyVout0S;
        } else if (target_port == RH_RTOVR_OUT_UVR_WDATA_0) {
            // 同 mul_scalar：先等若干拍（零码）再开路由，避免采到流水复位的 0。
            // 等待拍数 = 计算单元流水深度：FPMUL=7，LOGIC 浅 3 拍 -> 4。
            // 必须与 kRouteDlyVout0S / kVoutIqDly 同步移动（它们是同一条数据通路）。
            const auto zero_code = serialize_code(0u, 7);
            auto wait = make_instruction(1, 0, 0, 0, 0, 4, 0, 0, 0, zero_code, 7);
            file.para_data.insert(file.para_data.end(), wait.begin(), wait.end());
            dly = 0;
        }
        auto inst = make_instruction(1, 0, 0, loops, 0, dly, 0, 0, 0, code_bytes, 7);
        file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
        append_end(file, 7);
        files.push_back(file);
    }

    // ---- LOGIC 计算指令（11-bit：{smc_id_en[4:0], precision, opcode[3:0], vld}）----
    {
        IqInstructionFile file;
        file.para_iq_id = iq::IQ_ID_LOGIC;
        file.para_iq_name = iq::IQ_NAME_LOGIC;
        constexpr uint16_t kLogicCodeBits = 11u;
        file.para_width_bits = 41 + kLogicCodeBits;

        const auto code_bytes = serialize_code(para_logical_inst, kLogicCodeBits);
        append_nop_wait(file, kLogicCodeBits, compute_start_delay);
        auto inst = make_instruction(1, 0, 0, loops_pipeline, 0, kLogicIqDly, 0, 0, 0,
                                     code_bytes, kLogicCodeBits);
        file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
        append_end(file, kLogicCodeBits);
        files.push_back(file);
    }

    // ---- UR Write Port 0: output ----
    {
        IqInstructionFile file;
        file.para_iq_id = iq::IQ_ID_UR_WDATA_0;
        file.para_iq_name = iq::IQ_NAME_UR_WDATA_0;
        file.para_width_bits = 41 + ur_write_code_bits;

        const uint64_t code = rh_encode_ur_write_code(para_ur_write_crus[0], 0, para_smc_id_en);

        append_nop_wait(file, ur_write_code_bits, compute_start_delay);
        // 写流启动拍 = 预热 dly + 预热 loops + 1（RTL 波形实测：main dly 不影响启动）。
        // mul_scalar 用 7+3=10 对齐 FPMUL 深流水；LOGIC 通路数据 +7 拍即达
        // 写端口（vin+2/logic+2/vout+2/route+1），故预热总长取 8 拍。
        // 启动晚于数据 3 拍 => 写地址 s 采到数据 s+3（RTL 实测 +3 偏移的根因）。
        // [2026-10-26 跨 tile 修复] 预热必须 dly=0：embed=0 指令的 dly 仅在
        // r_wr_embed0_inst_cnt==0 时挂接（smi_iq_iic.v:716-720），该计数器跨
        // batch 残留=1，第 2 轮起 dly 被静默丢弃 => 写窗口提前 4 拍 =>
        // tileN 输出 = [上 tile 末 word]x4 + 本 tile 正确流前移 4 word
        // （板上 1147 token 与 RTL 仿真 stride=999 逐位一致的指纹）。
        // dly=0 后无可丢之 dly，loops=7 保持总预热 0+7+1=8 拍 = 首轮实测启动拍，
        // 各轮次写流逐位一致。
        auto wait = serialize_ur_wdata_inst(1, 0, 0, 7, 0, 0, 0, 0, 0,
                                            0, ur_write_code_bits);
        file.para_data.insert(file.para_data.end(), wait.begin(), wait.end());
        auto inst = serialize_ur_wdata_inst(1, 0, 0, loops_write, 0, kUrWdataDly, inc_w0,
                                            0, 0, code, ur_write_code_bits);
        file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
        // end 的 dly 同理必须恒 0：它是每 tile 第 3 条 embed=0 指令，挂接于
        // 3t+2≡0 (mod 128) 即 t≡42 (mod 128)（t=42 已板证无害、t=170 未覆盖）；
        // 归零后该队列不再有任何可挂接的非零 dly，行为跨全部 tile 严格一致。
        append_end(file, ur_write_code_bits, 0);
        files.push_back(file);
    }

    return files;
}

// ============================================================================
// serialize
// ============================================================================
std::vector<uint8_t> RotateHalfOpInstructions::serialize() const {
    std::vector<uint8_t> result;
    auto push_u32 = [&](uint32_t v) {
        result.push_back(v & 0xFF);
        result.push_back((v >> 8) & 0xFF);
        result.push_back((v >> 16) & 0xFF);
        result.push_back((v >> 24) & 0xFF);
    };

    push_u32(para_total_steps);
    push_u32(para_total_elements);
    push_u32(para_total_cycles);
    result.push_back(static_cast<uint8_t>(para_logical_inst & 0xFFu));
    result.push_back(static_cast<uint8_t>((para_logical_inst >> 8) & 0x07u));
    for (const auto& r : para_rtovr_routes) {
        result.push_back(r.first);
        result.push_back(r.second);
    }
    for (const auto& cru : para_ur_read_crus) {
        uint32_t ur_words[7];
        iq::UrIq::pack_cru_ur_words(cru, ur_words);
        for (int i = 0; i < 7; ++i) push_u32(ur_words[i]);
    }
    for (const auto& cru : para_ur_write_crus) {
        uint32_t ur_words[7];
        iq::UrIq::pack_cru_ur_words(cru, ur_words);
        for (int i = 0; i < 7; ++i) push_u32(ur_words[i]);
    }
    return result;
}

// ============================================================================
// Print
// ============================================================================
void print_rotate_half_instructions(const RotateHalfOpInstructions& insts) {
    std::cout << "=== RotateHalfInstructions ===\n"
              << "  total_steps:    " << insts.para_total_steps << "\n"
              << "  total_elements: " << insts.para_total_elements << "\n"
              << "  total_cycles:   " << insts.para_total_cycles << "\n"
              << "  logical_inst:   0x" << std::hex
              << static_cast<int>(insts.para_logical_inst) << std::dec << "\n"
              << "  rtovr_routes:   " << insts.para_rtovr_routes.size() << "\n"
              << "  ur_read_crus:   " << insts.para_ur_read_crus.size() << "\n"
              << "  ur_write_crus:  " << insts.para_ur_write_crus.size() << "\n";
}

} // namespace op
} // namespace aiacc
