#include "bitwise_and_op.h"
#include <iostream>
#include <iomanip>
#include <cstring>
#include <algorithm>
#include <stdexcept>
#include <map>
#include "../../iq/iq_id_defs.h"
#include "ur_code_extractor.h"
#include "bitwise_and_op_constants.h"
#include "bitwise_and_op_bank_conflict.h"
#include "bitwise_and_op_ur_inst.h"
#include "bitwise_and_op_rtovr_inst.h"
#include "bitwise_and_op_compute_inst.h"

namespace aiacc {
namespace op {

namespace {
constexpr uint8_t kMaxDlyField = 7;
template <typename EmitDummyFn>
uint8_t emit_dummy_for_long_delay(uint32_t& total_dly, EmitDummyFn&& emit_dummy) {
    while (total_dly > kMaxDlyField) { emit_dummy(); total_dly -= 8; }
    return static_cast<uint8_t>(total_dly);
}
} // anon

// ============================================================================
// 内部指令生成
// ============================================================================
static void gen_ur_insts_impl(const BitwiseAndParams& params, BitwiseAndInstructions& result) {
    iq::UrCru ur_read_cru;
    bwa_gen_ur_read_inst(params, 0, ur_read_cru);
    result.para_ur_read_crus.push_back(ur_read_cru);
    iq::UrCru ur_write_cru;
    bwa_gen_ur_write_inst(params, 0, ur_write_cru);
    result.para_ur_write_crus.push_back(ur_write_cru);
}

static void gen_compute_impl(const BitwiseAndParams& params, BitwiseAndInstructions& result) {
    if (params.para_use_vin_vout) {
        // VIN/VOUT 直通路由（与 sub/mul 算子相同的通路，兼容 FPGA 稀疏
        // RtoVR 路由表——UR_RDATA 只能路由进 VIN，LOGICAL 结果只能经
        // VOUT0 出来）：
        //   rtovr-14 (VIN0_S=14)    ← UR_RDATA_0(src=30): code=(30<<1)|1=0x3D
        //   rtovr-15 (VIN1_S=15)    ← UR_RDATA_1(src=31): code=(31<<1)|1=0x3F
        //   rtovr-11 (LOGIC_S0=11)  ← VIN0_D(src=11):     code=(11<<1)|1=0x17
        //   rtovr-12 (LOGIC_S1=12)  ← VIN1_D(src=12):     code=(12<<1)|1=0x19
        //   rtovr-16 (VOUT0_S=16)   ← LOGIC_D(src=10):    code=(10<<1)|1=0x15
        //   rtovr-35 (UVR_WDATA_0=35) ← VOUT0_D(src=13):  code=(13<<1)|1=0x1B
        // VIN0/VIN1/VOUT0 的使能流（IQ 68/69/70，公共定义 iq::IQ_ID_VIN*/VOUT0）
        // 由 get_iq_files 生成。
        result.para_rtovr_routes.push_back({BWA_RTOVR_OUT_DVR_VIN0_S,
                                            BWA_RTOVR_IN_UR_RDATA_0});
        result.para_rtovr_routes.push_back({BWA_RTOVR_OUT_DVR_VIN1_S,
                                            BWA_RTOVR_IN_UR_RDATA_1});
        result.para_rtovr_routes.push_back({BWA_RTOVR_OUT_DVR_LOGIC_S0,
                                            BWA_RTOVR_IN_DR_VIN0_D});
        result.para_rtovr_routes.push_back({BWA_RTOVR_OUT_DVR_LOGIC_S1,
                                            BWA_RTOVR_IN_DR_VIN1_D});
        result.para_rtovr_routes.push_back({BWA_RTOVR_OUT_DVR_VOUT0_S,
                                            BWA_RTOVR_IN_DR_LOGIC_D});
        result.para_rtovr_routes.push_back({BWA_RTOVR_OUT_UVR_WDATA_0,
                                            BWA_RTOVR_IN_DR_VOUT0_D});
    } else {
        // 原直连路由：
        //   rtovr-11 (LOGIC_S0=11)  ← UR_RDATA_0(src=30): code=(30<<1)|1=0x3D
        //   rtovr-12 (LOGIC_S1=12)  ← UR_RDATA_1(src=31): code=(31<<1)|1=0x3F
        //   rtovr-35 (UVR_WDATA_0=35) ← DR_LOGIC_D(src=10): code=(10<<1)|1=0x15
        result.para_rtovr_routes.push_back({BWA_RTOVR_OUT_DVR_LOGIC_S0, BWA_RTOVR_IN_UR_RDATA_0});
        result.para_rtovr_routes.push_back({BWA_RTOVR_OUT_DVR_LOGIC_S1, BWA_RTOVR_IN_UR_RDATA_1});
        result.para_rtovr_routes.push_back({BWA_RTOVR_OUT_UVR_WDATA_0, BWA_RTOVR_IN_DR_LOGIC_D});
    }
    iq::LogicalCru logical_cru;
    bwa_gen_logical_inst(params, logical_cru);
    result.para_logical_inst = iq::LogicalIq::pack_cru_logical(logical_cru);
}

// ============================================================================
// compile (AppOperatorRequest)
// ============================================================================
OpInstructionsBase* BitwiseAndOp::compile(const app::AppOperatorRequest& req) {
    BitwiseAndParams params;
    params.para_n = req.para_dimensions.para_n;
    params.para_c = req.para_dimensions.para_c;
    params.para_h = req.para_dimensions.para_h;
    params.para_w = req.para_dimensions.para_w;
    if (params.para_n==0||params.para_c==0||params.para_h==0||params.para_w==0)
        throw std::runtime_error("BitwiseAnd: invalid dimensions");

    params.para_dtype = BitwiseAndDataType::INT32; // default

    auto get_param = [&](const std::string& key, int def) -> int {
        auto it = req.para_parameters.find(key);
        if (it != req.para_parameters.end() && !it->second.para_data_i32.empty())
            return it->second.para_data_i32[0];
        return def;
    };
    params.para_input_bank  = get_param("input_bank", 0);
    params.para_input_addr  = get_param("input_addr", 0);
    params.para_scalar_bank = get_param("other_bank", 1);
    params.para_scalar_addr = get_param("other_addr", 0);
    params.para_output_bank = get_param("output_bank", 2);
    params.para_output_addr = get_param("output_addr", 0);

    // multi-SMC workaround:
    // - 显式参数 rtovr_read_extend_loops / rtovr_write_extend_loops 优先
    // - 若未给显式参数且提供了 num_smc>1，则默认补长 num_smc-1
    const int num_smc = get_param("num_smc", 1);
    const int default_rtovr_extend = (num_smc > 1) ? (num_smc - 1) : 0;
    auto clamp_loops = [](int loops) -> uint16_t {
        if (loops < 0) loops = 0;
        if (loops > 1023) loops = 1023;
        return static_cast<uint16_t>(loops);
    };

    int rtovr_read_extend_loops = get_param("rtovr_read_extend_loops", -1);
    if (rtovr_read_extend_loops < 0) rtovr_read_extend_loops = default_rtovr_extend;
    params.para_rtovr_read_extend_loops = clamp_loops(rtovr_read_extend_loops);

    int rtovr_write_extend_loops = get_param("rtovr_write_extend_loops", -1);
    if (rtovr_write_extend_loops < 0) rtovr_write_extend_loops = default_rtovr_extend;
    params.para_rtovr_write_extend_loops = clamp_loops(rtovr_write_extend_loops);

    BitwiseAndInstructions* insts = new BitwiseAndInstructions();
    *insts = compile(params);
    return insts;
}

// ============================================================================
// compile (BitwiseAndParams)
// ============================================================================
BitwiseAndInstructions BitwiseAndOp::compile(const BitwiseAndParams& params) {
    BitwiseAndInstructions result;
    result.para_dtype       = params.para_dtype;
    result.para_input_bank  = params.para_input_bank;
    result.para_scalar_bank = params.para_scalar_bank;
    result.para_output_bank = params.para_output_bank;
    result.para_input_addr  = params.para_input_addr;
    result.para_scalar_addr = params.para_scalar_addr;
    result.para_output_addr = params.para_output_addr;
    result.para_rtovr_read_extend_loops = params.para_rtovr_read_extend_loops;
    result.para_rtovr_write_extend_loops = params.para_rtovr_write_extend_loops;
    result.para_use_vin_vout = params.para_use_vin_vout;

    result.para_num_slots = compute_slot_allocation_bwa(
        params, result.para_slot_accesses, result.para_port_slots);
    result.para_bank_mode = (result.para_num_slots > 1)
                           ? BitwiseAndBankMode::SAME_BANK : BitwiseAndBankMode::DIFF_BANK;

    std::cout << "[BitwiseAnd] Bank config:\n"
              << "  Input:  Bank=" << (int)params.para_input_bank
              << ", Addr=" << (int)params.para_input_addr << "\n"
              << "  Scalar: Bank=" << (int)params.para_scalar_bank
              << ", Addr=" << (int)params.para_scalar_addr << "\n"
              << "  Output: Bank=" << (int)params.para_output_bank
              << ", Addr=" << (int)params.para_output_addr << "\n";
    if (params.para_rtovr_read_extend_loops > 0 ||
        params.para_rtovr_write_extend_loops > 0) {
        std::cout << "  RTOVR extend loops: read=+" << (int)params.para_rtovr_read_extend_loops
                  << ", write=+" << (int)params.para_rtovr_write_extend_loops << "\n";
    }

    const uint32_t total_elems    = params.para_n * params.para_c * params.para_h * params.para_w;
    const uint32_t elems_per_word = params.get_elems_per_word();
    const uint32_t total_steps    = (total_elems + elems_per_word - 1) / elems_per_word;

    result.para_total_steps    = total_steps;
    result.para_total_elements = total_elems;
    const uint32_t w_steps     = params.para_w / elems_per_word;
    const uint32_t outer_loops = params.para_n * params.para_c * params.para_h;
    result.para_embed_loops    = static_cast<uint16_t>(outer_loops);
    result.para_inner_loops    = static_cast<uint16_t>(w_steps);

    gen_ur_insts_impl(params, result);
    gen_compute_impl(params, result);

    // LOGICAL is single-cycle (no pipeline latency like FPMUL's 4 cycles)
    constexpr uint32_t LOGICAL_LATENCY = 2;
    constexpr uint32_t BATCH = 4;
    if (result.para_num_slots <= 1) {
        result.para_total_cycles = LOGICAL_LATENCY + (total_steps - 1) * BATCH;
    } else {
        result.para_total_cycles = total_steps * BATCH + LOGICAL_LATENCY + total_steps * BATCH;
    }
    return result;
}

// ============================================================================
// get_iq_files
// ============================================================================
std::vector<IqInstructionFile> BitwiseAndInstructions::get_iq_files() const {
    std::vector<IqInstructionFile> files;

    constexpr uint32_t BITS_EMBED=3, BITS_EMBED_END=6, BITS_LOOPS=10;
    constexpr uint32_t BITS_COND=7, BITS_DLY=3, BITS_INC=4, BITS_INC_EMBED=6;
    constexpr uint32_t MASK_EMBED=(1u<<BITS_EMBED)-1, MASK_EMBED_END=(1u<<BITS_EMBED_END)-1;
    constexpr uint32_t MASK_LOOPS=(1u<<BITS_LOOPS)-1, MASK_COND=(1u<<BITS_COND)-1;
    constexpr uint32_t MASK_DLY=(1u<<BITS_DLY)-1, MASK_INC=(1u<<BITS_INC)-1;
    constexpr uint32_t MASK_INC_EMBED=(1u<<BITS_INC_EMBED)-1;

    auto serialize_header_bits = [&](uint8_t vld, uint8_t jump, uint8_t embed,
        uint16_t loops, uint8_t cond, uint8_t dly, uint8_t inc,
        uint8_t embed_end_bits, uint8_t inc_embed_bits) -> uint64_t {
        uint64_t bits = 0; uint32_t pos = 0;
        uint8_t embed_end = (embed==0) ? (embed_end_bits & MASK_EMBED_END) : 0u;
        uint8_t inc_embed = (embed==0) ? (inc_embed_bits & MASK_INC_EMBED) : 0u;
        bits |= (uint64_t)(inc_embed & MASK_INC_EMBED) << pos; pos += BITS_INC_EMBED;
        bits |= (uint64_t)(inc & MASK_INC) << pos; pos += BITS_INC;
        bits |= (uint64_t)(dly & MASK_DLY) << pos; pos += BITS_DLY;
        bits |= (uint64_t)(cond & MASK_COND) << pos; pos += BITS_COND;
        bits |= (uint64_t)(loops & MASK_LOOPS) << pos; pos += BITS_LOOPS;
        bits |= (uint64_t)(embed_end & MASK_EMBED_END) << pos; pos += BITS_EMBED_END;
        bits |= (uint64_t)(embed & MASK_EMBED) << pos; pos += BITS_EMBED;
        bits |= (uint64_t)(jump & 1u) << pos; pos += 1;
        bits |= (uint64_t)(vld & 1u) << pos;
        return bits;
    };

    auto serialize_header = [&](uint8_t vld, uint8_t jump, uint8_t embed,
        uint16_t loops, uint8_t cond, uint8_t dly, uint8_t inc,
        uint8_t embed_end_bits, uint8_t inc_embed_bits) -> std::vector<uint8_t> {
        uint64_t bits = serialize_header_bits(vld,jump,embed,loops,cond,dly,inc,embed_end_bits,inc_embed_bits);
        std::vector<uint8_t> bytes;
        for (int i=5;i>=0;--i) bytes.push_back(static_cast<uint8_t>((bits>>(i*8))&0xFF));
        return bytes;
    };

    auto serialize_code = [](uint64_t code, uint16_t code_bits) -> std::vector<uint8_t> {
        std::vector<uint8_t> bytes;
        uint16_t num_bytes = (code_bits+7)/8;
        for (int i=num_bytes-1;i>=0;--i) bytes.push_back(static_cast<uint8_t>((code>>(i*8))&0xFF));
        return bytes;
    };

    auto make_instruction = [&](uint8_t vld, uint8_t jump, uint8_t embed, uint16_t loops,
        uint8_t cond, uint8_t dly, int8_t inc, uint8_t embed_end_bits, uint8_t inc_embed_bits,
        const std::vector<uint8_t>& code_bytes, int code_bits=-1) -> std::vector<uint8_t> {
        if (code_bits > 0 && code_bits <= 23) {
            uint64_t h = serialize_header_bits(vld,jump,embed,loops,cond,dly,
                static_cast<uint8_t>(inc&0xF), embed_end_bits, inc_embed_bits);
            uint64_t c = 0;
            for (uint8_t b : code_bytes) c = (c<<8)|b;
            if (code_bits<64) c &= ((1ULL<<code_bits)-1);
            uint64_t total = (h<<code_bits)|c;
            int total_width = 41+code_bits;
            int num_bytes = (total_width+7)/8;
            std::vector<uint8_t> ret;
            for (int i=num_bytes-1;i>=0;--i) ret.push_back(static_cast<uint8_t>((total>>(i*8))&0xFF));
            return ret;
        } else {
            auto header = serialize_header(vld,jump,embed,loops,cond,dly,
                static_cast<uint8_t>(inc&0xF), embed_end_bits, inc_embed_bits);
            header.insert(header.end(), code_bytes.begin(), code_bytes.end());
            return header;
        }
    };

    auto serialize_ur_wdata_inst = [&](uint8_t vld, uint8_t jump, uint8_t embed,
        uint16_t loops, uint8_t cond, uint8_t dly, uint8_t inc,
        uint8_t embed_end_bits, uint8_t inc_embed_bits, uint64_t code_33) -> std::vector<uint8_t> {
        uint64_t header = serialize_header_bits(vld,jump,embed,loops,cond,dly,inc,embed_end_bits,inc_embed_bits);
        unsigned __int128 inst_74 = (static_cast<unsigned __int128>(header) << 33) |
            static_cast<unsigned __int128>(code_33 & 0x1FFFFFFFFULL);
        std::vector<uint8_t> bytes;
        for (int i=9;i>=0;--i) bytes.push_back(static_cast<uint8_t>((inst_74>>(i*8))&0xFF));
        return bytes;
    };

    const uint16_t loops_inner = (para_total_steps >= 1) ? (para_total_steps - 1) : 0;
    const uint8_t inc_inner = 1u;
    // LOGICAL is single-cycle, much less pipeline extra needed vs FPMUL's 10
    constexpr uint16_t kLogicalPipelineExtra = 4;
    constexpr uint32_t kMaxLoopsField = 1023u;  // 10-bit loops field
    const uint32_t read_route_extra_loops =
        static_cast<uint32_t>(para_rtovr_read_extend_loops);
    const uint32_t write_route_extra_loops =
        static_cast<uint32_t>(para_rtovr_write_extend_loops);
    auto clamp_loops_field = [&](uint32_t loops) -> uint16_t {
        return static_cast<uint16_t>(std::min<uint32_t>(loops, kMaxLoopsField));
    };
    auto add_route_extension = [&](uint32_t base_loops, bool is_read_route) -> uint16_t {
        uint32_t loops = base_loops;
        loops += is_read_route ? read_route_extra_loops : write_route_extra_loops;
        return clamp_loops_field(loops);
    };

    const uint8_t num_slots = (para_num_slots > 0) ? para_num_slots : 1;
    const bool use_bc_unroll = (num_slots > 1);

    uint32_t nop_bank_global = 7u;
    bool is_rw_conflict = false, is_triple_conflict = false;
    if (use_bc_unroll) {
        const uint32_t r0_bank = aiacc::op::extract_ur_read_port0_code(para_ur_read_crus[0]);
        const uint32_t r1_bank = aiacc::op::extract_ur_read_port1_code(para_ur_read_crus[0]);
        const uint32_t w0_bank = aiacc::op::extract_ur_write_port0_code(para_ur_write_crus[0]);
        const uint32_t input_bank  = (r0_bank>>1)&0x7u;
        const uint32_t scalar_bank = (r1_bank>>1)&0x7u;
        const uint32_t output_bank = (w0_bank>>1)&0x7u;
        is_triple_conflict = (input_bank==scalar_bank && input_bank==output_bank);
        is_rw_conflict = (!is_triple_conflict && input_bank!=scalar_bank);
        for (uint32_t b=7;;b=(b==0)?7:b-1) {
            if (b!=input_bank && b!=scalar_bank && b!=output_bank) { nop_bank_global=b; break; }
            if (b==0) { nop_bank_global=7; break; }
        }
    }
    const uint32_t nop_read_code = (nop_bank_global<<1)|0u;

    auto set_ur_code_addr = [](uint32_t code, uint32_t new_addr) -> uint32_t {
        return (code & ~(0xFFu<<4)) | ((new_addr & 0xFFu)<<4);
    };

    // UR Read Port 0: input (INC=1, same as mul)
    {
        IqInstructionFile file;
        file.para_iq_id      = iq::IQ_ID_UR_RDATA_0;
        file.para_iq_name    = iq::IQ_NAME_UR_RDATA_0;
        file.para_width_bits = 41+17;
        uint32_t base_code = aiacc::op::extract_ur_read_port0_code(para_ur_read_crus[0]);
        auto zero_code = serialize_code(0, 17);
        if (use_bc_unroll) {
            auto nop_bytes  = serialize_code(nop_read_code, 17);
            auto read_bytes = serialize_code(base_code, 17);
            auto init = make_instruction(1,0,1u,loops_inner,0,0,1,0u,0u,zero_code,17);
            file.para_data.insert(file.para_data.end(), init.begin(), init.end());
            if (is_triple_conflict) {
                auto b1 = make_instruction(1,0,0u,0,0,0,0,0u,0x01,read_bytes,17);
                file.para_data.insert(file.para_data.end(), b1.begin(), b1.end());
                auto b2 = make_instruction(1,0,0u,0,0,0,0,0u,0x01,nop_bytes,17);
                file.para_data.insert(file.para_data.end(), b2.begin(), b2.end());
                auto b3 = make_instruction(1,0,0u,0,0,0,0,0x01,0x01,nop_bytes,17);
                file.para_data.insert(file.para_data.end(), b3.begin(), b3.end());
            } else {
                auto body = make_instruction(1,0,0u,0,0,0,0,0u,0x01,read_bytes,17);
                file.para_data.insert(file.para_data.end(), body.begin(), body.end());
                auto end_nop = make_instruction(1,0,0u,0,0,0,0,0x01,0x01,nop_bytes,17);
                file.para_data.insert(file.para_data.end(), end_nop.begin(), end_nop.end());
            }
        } else {
            auto code_bytes = serialize_code(base_code, 17);
            auto inst = make_instruction(1,0,0u,loops_inner,0,0,inc_inner,0u,0u,code_bytes,17);
            file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
        }
        auto end_inst = make_instruction(1,1,0,0,0,0,0,0u,0u,zero_code,17);
        file.para_data.insert(file.para_data.end(), end_inst.begin(), end_inst.end());
        files.push_back(file);
    }

    // UR Read Port 1: scalar (INC=0! This is the key broadcast difference)
    {
        IqInstructionFile file;
        file.para_iq_id      = iq::IQ_ID_UR_RDATA_1;
        file.para_iq_name    = iq::IQ_NAME_UR_RDATA_1;
        file.para_width_bits = 41+17;
        auto zero_code = serialize_code(0, 17);
        if (use_bc_unroll) {
            uint32_t base_code = aiacc::op::extract_ur_read_port1_code(para_ur_read_crus[0]);
            auto nop_bytes  = serialize_code(nop_read_code, 17);
            auto read_bytes = serialize_code(base_code, 17);
            // INC=0 for scalar broadcast (address never changes)
            auto init = make_instruction(1,0,1u,loops_inner,0,0,0,0u,0u,zero_code,17);
            file.para_data.insert(file.para_data.end(), init.begin(), init.end());
            if (is_triple_conflict) {
                auto b1 = make_instruction(1,0,0u,0,0,0,0,0u,0x01,nop_bytes,17);
                file.para_data.insert(file.para_data.end(), b1.begin(), b1.end());
                auto b2 = make_instruction(1,0,0u,0,0,0,0,0u,0x01,read_bytes,17);
                file.para_data.insert(file.para_data.end(), b2.begin(), b2.end());
                auto b3 = make_instruction(1,0,0u,0,0,0,0,0x01,0x01,nop_bytes,17);
                file.para_data.insert(file.para_data.end(), b3.begin(), b3.end());
            } else if (is_rw_conflict) {
                auto b1 = make_instruction(1,0,0u,0,0,0,0,0u,0x01,read_bytes,17);
                file.para_data.insert(file.para_data.end(), b1.begin(), b1.end());
                auto b2 = make_instruction(1,0,0u,0,0,0,0,0x01,0x01,nop_bytes,17);
                file.para_data.insert(file.para_data.end(), b2.begin(), b2.end());
            } else {
                auto b1 = make_instruction(1,0,0u,0,0,0,0,0u,0x01,nop_bytes,17);
                file.para_data.insert(file.para_data.end(), b1.begin(), b1.end());
                auto b2 = make_instruction(1,0,0u,0,0,0,0,0x01,0x01,read_bytes,17);
                file.para_data.insert(file.para_data.end(), b2.begin(), b2.end());
            }
        } else {
            uint32_t base_code = aiacc::op::extract_ur_read_port1_code(para_ur_read_crus[0]);
            auto code_bytes = serialize_code(base_code, 17);
            // INC=0: scalar address never changes (broadcast)
            auto inst = make_instruction(1,0,0u,loops_inner,0,0,0,0u,0u,code_bytes,17);
            file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
        }
        auto end_inst = make_instruction(1,1,0,0,0,0,0,0u,0u,zero_code,17);
        file.para_data.insert(file.para_data.end(), end_inst.begin(), end_inst.end());
        files.push_back(file);
    }

    // RtoVR routing IQ files
    for (const auto& route : para_rtovr_routes) {
        const uint8_t target_port = route.first;
        const uint8_t src_id      = route.second;
        // VIN 模式下 VIN0_S/VIN1_S 路由承载 UR 读流，同样按读路由处理
        const bool is_read_route = (target_port == BWA_RTOVR_OUT_DVR_LOGIC_S0 ||
                                    target_port == BWA_RTOVR_OUT_DVR_LOGIC_S1 ||
                                    target_port == BWA_RTOVR_OUT_DVR_VIN0_S ||
                                    target_port == BWA_RTOVR_OUT_DVR_VIN1_S);
        IqInstructionFile file;
        // Use a dedicated RtoVR IQ ID for LOGIC routing
        file.para_iq_id      = is_read_route ? iq::IQ_ID_RTOVR_TO_FPMUL
                                             : iq::IQ_ID_RTOVR_TO_UR;
        file.para_iq_name    = "rtovr-" + std::to_string(target_port);
        file.para_width_bits = 41+7;
        const uint8_t route_code = static_cast<uint8_t>((src_id<<1)|1u);
        auto code_bytes = serialize_code(route_code, 7);
        auto zero_code  = serialize_code(0u, 7);

        if (use_bc_unroll && is_read_route) {
            uint16_t total_data_cycles = static_cast<uint16_t>(static_cast<uint32_t>(num_slots)*(loops_inner+1));
            uint16_t route_loops = add_route_extension(
                static_cast<uint32_t>(total_data_cycles - 1), true);
            uint32_t total_dly = 2u;
            emit_dummy_for_long_delay(total_dly, [&]() {
                auto dummy = make_instruction(1,0,0,0,0,kMaxDlyField,0,0,0,zero_code,7);
                file.para_data.insert(file.para_data.end(), dummy.begin(), dummy.end());
            });
            uint8_t dly = static_cast<uint8_t>(total_dly);
            auto inst = make_instruction(1,0,0u,route_loops,0,dly,0,0u,0u,code_bytes,7);
            file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
        } else if (para_use_vin_vout) {
            // VIN/VOUT 直通时序（镜像 sub/mul 已在 RTL 验证的调度，按
            // LOGICAL 单周期相对 FPMUL 4 级流水整体提前 3 拍折算）：
            //   UR 读 dly=0 → VIN 路由 dly=1 → LOGIC_S 路由 dly=2 → LOGICAL dly=2
            //   → VOUT0 路由 dly=5 → UVR 路由 dly=6 → UR-W0 dly=8
            // （VIN/VOUT0 使能流见下方 IQ 68/69/70 段。）
            // 该分支仅与无 bank 冲突的流式路径组合调度过（bitwise_and LSU
            // 流程）；bc_unroll 组合未校准。
            uint8_t base_dly;
            if (target_port == BWA_RTOVR_OUT_DVR_VIN0_S || target_port == BWA_RTOVR_OUT_DVR_VIN1_S) {
                base_dly = 1u;  // UR rdata → VIN 暂存
            } else if (target_port == BWA_RTOVR_OUT_DVR_LOGIC_S0 ||
                       target_port == BWA_RTOVR_OUT_DVR_LOGIC_S1) {
                base_dly = 2u;  // VIN_D → LOGICAL 操作数
            } else if (target_port == BWA_RTOVR_OUT_DVR_VOUT0_S) {
                base_dly = 5u;  // LOGIC_D → VOUT0 暂存
            } else {
                base_dly = 6u;  // VOUT0_D → UR 写数据
            }
            // LOGICAL 单周期使所有 dly ≤ 6，无需 dummy 拼接（mul 的 8/9 需要）。
            const uint8_t dly = base_dly;
            // 所有路由统一使用宽裕窗口（loops_inner + kLogicalPipelineExtra）：
            // 多余的 sel 周期只会在流尾重复路由寄存器保持值，UR-W0 不会
            // 把它们写出（sub/mul 的宽裕窗口同款策略）。
            const uint16_t route_loops = add_route_extension(
                static_cast<uint32_t>(loops_inner) + kLogicalPipelineExtra, is_read_route);
            auto inst = make_instruction(1,0,0u,route_loops,0,dly,0,0u,0u,code_bytes,7);
            file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
        } else {
            uint32_t route_loops_base;
            if (use_bc_unroll) {
                uint16_t tdc = static_cast<uint16_t>(static_cast<uint32_t>(num_slots)*(loops_inner+1));
                route_loops_base = static_cast<uint32_t>(tdc + kLogicalPipelineExtra - 1);
            } else {
                // LOGICAL single-cycle: write route needs less delay than FPMUL
                route_loops_base = is_read_route
                    ? static_cast<uint32_t>(loops_inner)
                    : static_cast<uint32_t>(loops_inner + kLogicalPipelineExtra);
            }
            uint16_t route_loops = add_route_extension(route_loops_base, is_read_route);
            uint8_t base_dly = is_read_route ? 1u : (use_bc_unroll ? 5u : 3u);
            uint32_t total_dly = static_cast<uint32_t>(base_dly);
            emit_dummy_for_long_delay(total_dly, [&]() {
                auto dummy = make_instruction(1,0,0,0,0,kMaxDlyField,0,0,0,zero_code,7);
                file.para_data.insert(file.para_data.end(), dummy.begin(), dummy.end());
            });
            uint8_t dly = static_cast<uint8_t>(total_dly);
            auto inst = make_instruction(1,0,0u,route_loops,0,dly,0,0u,0u,code_bytes,7);
            file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
        }
        auto end_code = serialize_code(0u, 7);
        auto end_inst = make_instruction(1,1,0,0,0,0,0,0u,0u,end_code,7);
        file.para_data.insert(file.para_data.end(), end_inst.begin(), end_inst.end());
        files.push_back(file);
    }

    // ------------------------------------------------------------------
    // VIN/VOUT0 使能流 (IQ 68/69/70)
    // VIN0/VIN1/VOUT0 是 CRU vld 门控的一级暂存寄存器（IPR/OPR），
    // {smc_id_en, vld} 需要在整条数据流 + drain 期间保持有效：
    //   VIN 使能 dly=1（跟随 VIN 路由），VOUT0 使能 dly=5（跟随 VOUT0 路由，
    //   按 LOGICAL 单周期比 FPMUL 快 3 拍折算；mul 为 8），
    //   与 sub/mul 算子同款结构。多余的使能周期只会重复捕获保持值，无害。
    // ------------------------------------------------------------------
    if (para_use_vin_vout) {
        constexpr uint8_t kDefaultSmcIdEn = 31;  // GPLPU V1.0: enable SMC0..SMC31
        const uint8_t vin_code = static_cast<uint8_t>(((kDefaultSmcIdEn & 0x1Fu) << 1) | 1u);
        const uint16_t vin_loops = clamp_loops_field(
            static_cast<uint32_t>(loops_inner) + kLogicalPipelineExtra + 8u);
        auto append_vin_iq = [&](uint32_t iq_id, const char* name, uint8_t dly) {
            IqInstructionFile file;
            file.para_iq_id      = iq_id;
            file.para_iq_name    = name;
            file.para_width_bits = 41 + 7;
            auto code_bytes = serialize_code(vin_code, 7);
            auto zero_code  = serialize_code(0u, 7);
            auto inst = make_instruction(1, 0, 0u, vin_loops, 0, dly, 0, 0u, 0u, code_bytes, 7);
            file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
            auto end_inst = make_instruction(1, 1, 0, 0, 0, 0, 0, 0u, 0u, zero_code, 7);
            file.para_data.insert(file.para_data.end(), end_inst.begin(), end_inst.end());
            files.push_back(file);
        };
        append_vin_iq(iq::IQ_ID_VIN0,  "68_vin0",  1u);
        append_vin_iq(iq::IQ_ID_VIN1,  "69_vin1",  1u);
        append_vin_iq(iq::IQ_ID_VOUT0, "70_vout0", 5u);
    }

    // LOGICAL compute instruction (11-bit code, includes smc_id_en)
    {
        IqInstructionFile file;
        file.para_iq_id      = iq::IQ_ID_LOGIC;
        file.para_iq_name    = iq::IQ_NAME_LOGIC;
        file.para_width_bits = 41+11;
        auto code_bytes = serialize_code(para_logical_inst, 11);
        auto zero_code  = serialize_code(0u, 11);
        // LOGICAL is single-cycle, so DLY is smaller than FPMUL
        uint32_t total_dly = use_bc_unroll ? 3u : 2u;
        emit_dummy_for_long_delay(total_dly, [&]() {
            auto dummy = make_instruction(1,0,0,0,0,kMaxDlyField,0,0,0,zero_code,11);
            file.para_data.insert(file.para_data.end(), dummy.begin(), dummy.end());
        });
        uint8_t dly = static_cast<uint8_t>(total_dly);
        uint16_t logic_loops;
        if (use_bc_unroll) {
            uint16_t tdc = static_cast<uint16_t>(static_cast<uint32_t>(num_slots)*(loops_inner+1));
            logic_loops = static_cast<uint16_t>(tdc + kLogicalPipelineExtra - 1);
        } else {
            logic_loops = static_cast<uint16_t>(loops_inner + kLogicalPipelineExtra);
        }
        auto inst = make_instruction(1,0,0u,logic_loops,0,dly,0,0u,0u,code_bytes,11);
        file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
        auto end_code2 = serialize_code(0u, 11);
        auto end_inst = make_instruction(1,1,0,0,0,0,0,0u,0u,end_code2,11);
        file.para_data.insert(file.para_data.end(), end_inst.begin(), end_inst.end());
        files.push_back(file);
    }

    // UR Write Port 0: output
    {
        IqInstructionFile file;
        file.para_iq_id      = iq::IQ_ID_UR_WDATA_0;
        file.para_iq_name    = iq::IQ_NAME_UR_WDATA_0;
        file.para_width_bits = 41+33;
        uint64_t base_code = aiacc::op::extract_ur_write_port0_code(para_ur_write_crus[0]);
        if (use_bc_unroll) {
            auto dummy = serialize_ur_wdata_inst(1,0,7u,0,0,0,0,0,0,0);
            file.para_data.insert(file.para_data.end(), dummy.begin(), dummy.end());
            auto init = serialize_ur_wdata_inst(1,0,1u,loops_inner,0,0,1,0u,0u,0);
            file.para_data.insert(file.para_data.end(), init.begin(), init.end());
            if (is_triple_conflict) {
                auto b1 = serialize_ur_wdata_inst(1,0,0u,0,0,3,0,0u,0x01,0);
                file.para_data.insert(file.para_data.end(), b1.begin(), b1.end());
                auto b2 = serialize_ur_wdata_inst(1,0,0u,0,0,0,0,0u,0x01,0);
                file.para_data.insert(file.para_data.end(), b2.begin(), b2.end());
                auto b3 = serialize_ur_wdata_inst(1,0,0u,0,0,0,0,0x01,0x01,base_code);
                file.para_data.insert(file.para_data.end(), b3.begin(), b3.end());
            } else if (is_rw_conflict) {
                auto b1 = serialize_ur_wdata_inst(1,0,0u,0,0,3,0,0u,0x01,0);
                file.para_data.insert(file.para_data.end(), b1.begin(), b1.end());
                auto b2 = serialize_ur_wdata_inst(1,0,0u,0,0,0,0,0x01,0x01,base_code);
                file.para_data.insert(file.para_data.end(), b2.begin(), b2.end());
            } else {
                auto body = serialize_ur_wdata_inst(1,0,0u,0,0,5,0,0u,0x01,base_code);
                file.para_data.insert(file.para_data.end(), body.begin(), body.end());
                auto end_nop = serialize_ur_wdata_inst(1,0,0u,0,0,0,0,0x01,0x01,0);
                file.para_data.insert(file.para_data.end(), end_nop.begin(), end_nop.end());
            }
        } else {
            if (para_use_vin_vout) {
                // VIN/VOUT 直通: 写回节拍推迟到 8（DLY 顶格 7 放不下，
                // 用 1 条 8 拍 dummy + DLY=0 拼出），对齐 VOUT0_D →
                // UVR_WDATA_0 路由(6) 之后的到达时刻（mul/sub 同款结构，
                // 按 LOGICAL 单周期比 FPMUL 快 3 拍折算：mul 为 11）。
                auto dummy = serialize_ur_wdata_inst(1, 0, 7u, 0, 0, kMaxDlyField, 0, 0u, 0u, 0);
                file.para_data.insert(file.para_data.end(), dummy.begin(), dummy.end());
                auto inst = serialize_ur_wdata_inst(1, 0, 0u, loops_inner, 0, 0, inc_inner, 0u, 0u, base_code);
                file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
            } else {
                // No conflict: LOGICAL single-cycle → DLY=4 (vs mul's DLY=7 for FPMUL pipeline)
                auto inst = serialize_ur_wdata_inst(1,0,0u,loops_inner,0,4,inc_inner,0u,0u,base_code);
                file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
            }
        }
        auto end_inst = serialize_ur_wdata_inst(1,1,0,0,0,2,0,0u,0u,0);
        file.para_data.insert(file.para_data.end(), end_inst.begin(), end_inst.end());
        files.push_back(file);
    }

    return files;
}

// ============================================================================
// serialize
// ============================================================================
std::vector<uint8_t> BitwiseAndInstructions::serialize() const {
    std::vector<uint8_t> result;
    auto push_u32 = [&](uint32_t v) {
        result.push_back(v&0xFF); result.push_back((v>>8)&0xFF);
        result.push_back((v>>16)&0xFF); result.push_back((v>>24)&0xFF);
    };
    push_u32(para_total_steps);
    push_u32(para_total_elements);
    push_u32(para_total_cycles);
    result.push_back(static_cast<uint8_t>(para_logical_inst & 0xFFu));
    result.push_back(static_cast<uint8_t>((para_logical_inst >> 8) & 0x07u));
    for (const auto& r : para_rtovr_routes) { result.push_back(r.first); result.push_back(r.second); }
    for (const auto& cru : para_ur_read_crus) {
        uint32_t ur_words[7]; iq::UrIq::pack_cru_ur_words(cru, ur_words);
        for (int i=0;i<7;++i) push_u32(ur_words[i]);
    }
    for (const auto& cru : para_ur_write_crus) {
        uint32_t ur_words[7]; iq::UrIq::pack_cru_ur_words(cru, ur_words);
        for (int i=0;i<7;++i) push_u32(ur_words[i]);
    }
    return result;
}

// ============================================================================
// OpBase interface
// ============================================================================
std::string BitwiseAndOp::get_name() const { return "BitwiseAnd"; }

bool BitwiseAndOp::calculate_golden(const app::AppOperatorRequest& req,
                                     std::vector<uint8_t>& golden_bin) {
    golden_bin.clear();
    const auto& inputs = req.para_inputs;
    std::vector<int32_t> input_i32;
    int32_t scalar_val = 0;

    if (inputs.find("input_tensor") != inputs.end()) {
        const auto& t = inputs.at("input_tensor");
        input_i32 = t.para_data_i32;
    }
    if (inputs.find("scalar_value") != inputs.end()) {
        const auto& s = inputs.at("scalar_value");
        if (!s.para_data_i32.empty()) scalar_val = s.para_data_i32[0];
    }

    for (size_t i = 0; i < input_i32.size(); ++i) {
        int32_t out = input_i32[i] & scalar_val;
        uint32_t bits;
        memcpy(&bits, &out, sizeof(int32_t));
        golden_bin.push_back(bits & 0xFF);
        golden_bin.push_back((bits>>8) & 0xFF);
        golden_bin.push_back((bits>>16) & 0xFF);
        golden_bin.push_back((bits>>24) & 0xFF);
    }
    return true;
}

bool BitwiseAndOp::generate_data(const app::AppOperatorRequest& req,
                                  std::vector<uint8_t>& input_bin,
                                  std::vector<uint8_t>& other_bin,
                                  std::vector<uint8_t>& alpha_bin) {
    input_bin.clear();
    other_bin.clear();
    alpha_bin.clear();
    const auto& inputs = req.para_inputs;

    // Write input tensor (same as mul: each int32 → 4 bytes LE)
    auto write_i32 = [](std::vector<uint8_t>& out, const std::vector<int32_t>& data) {
        for (int32_t v : data) {
            uint32_t bits;
            memcpy(&bits, &v, sizeof(int32_t));
            out.push_back(bits & 0xFF);
            out.push_back((bits>>8) & 0xFF);
            out.push_back((bits>>16) & 0xFF);
            out.push_back((bits>>24) & 0xFF);
        }
    };

    if (inputs.find("input_tensor") != inputs.end()) {
        const auto& t = inputs.at("input_tensor");
        write_i32(input_bin, t.para_data_i32);
    }

    // Scalar broadcast: replicate scalar 4 times to fill 128-bit word
    if (inputs.find("scalar_value") != inputs.end()) {
        const auto& s = inputs.at("scalar_value");
        int32_t scalar_val = s.para_data_i32.empty() ? 0 : s.para_data_i32[0];
        uint32_t bits;
        memcpy(&bits, &scalar_val, sizeof(int32_t));
        // Replicate 4 times for INT32 (4 × 32bit = 128bit)
        for (int k = 0; k < 4; ++k) {
            other_bin.push_back(bits & 0xFF);
            other_bin.push_back((bits>>8) & 0xFF);
            other_bin.push_back((bits>>16) & 0xFF);
            other_bin.push_back((bits>>24) & 0xFF);
        }
    }
    return true;
}

void BitwiseAndOp::fill_random_request(app::AppOperatorRequest& req,
                                        std::mt19937& rng,
                                        std::uniform_real_distribution<float>& data_dist,
                                        const std::string& dtype_str) {
    req.para_operator = "BitwiseAnd";
    uint32_t total = req.para_dimensions.para_n * req.para_dimensions.para_c *
                     req.para_dimensions.para_h * req.para_dimensions.para_w;

    // Generate random integer input tensor
    app::AppTensorDesc input_desc;
    input_desc.para_name  = "input_tensor";
    input_desc.para_dtype = app::AppDataType::INT32;
    input_desc.para_shape = {req.para_dimensions.para_n, req.para_dimensions.para_c,
                             req.para_dimensions.para_h, req.para_dimensions.para_w};
    std::uniform_int_distribution<int32_t> int_dist(-1000000, 1000000);
    for (uint32_t i = 0; i < total; ++i)
        input_desc.para_data_i32.push_back(int_dist(rng));
    req.para_inputs["input_tensor"] = input_desc;

    // Generate random scalar
    app::AppTensorDesc scalar_desc;
    scalar_desc.para_name = "scalar_value";
    scalar_desc.para_dtype = app::AppDataType::INT32;
    scalar_desc.para_data_i32.push_back(int_dist(rng));
    req.para_inputs["scalar_value"] = scalar_desc;

    // Bank allocation: 3 different banks
    std::vector<int> banks = {0,1,2,3,4,5,6,7};
    std::shuffle(banks.begin(), banks.end(), rng);
    int input_bank  = banks[0];
    int scalar_bank = banks[1];
    int output_bank = banks[2];

    uint32_t elems_per_word = 4u; // INT32
    uint32_t words_needed = (total + elems_per_word - 1) / elems_per_word;

    // Scalar only needs 1 word, so scalar bank is very light
    auto set_int_param = [&req](const std::string& name, int val) {
        app::AppTensorDesc d;
        d.para_data_i32.push_back(val);
        req.para_parameters[name] = d;
    };
    set_int_param("input_bank",  input_bank);
    set_int_param("other_bank", scalar_bank);
    set_int_param("output_bank", output_bank);
    set_int_param("input_addr",  0);
    set_int_param("other_addr", 0);
    set_int_param("output_addr", 0);
}

// ============================================================================
// Print
// ============================================================================
void print_bitwise_and_instructions(const BitwiseAndInstructions& insts) {
    std::cout << "=== BitwiseAndInstructions ===\n"
              << "  total_steps:    " << insts.para_total_steps    << "\n"
              << "  total_elements: " << insts.para_total_elements << "\n"
              << "  total_cycles:   " << insts.para_total_cycles   << "\n"
              << "  logical_inst:   0x" << std::hex << (int)insts.para_logical_inst << std::dec << "\n"
              << "  bank_mode:      "
              << (insts.para_bank_mode == BitwiseAndBankMode::DIFF_BANK ? "DIFF_BANK" : "SAME_BANK")
              << "\n";
}

// ============================================================================
// Register
// ============================================================================
REGISTER_OP(BitwiseAndOp);

}  // namespace op
}  // namespace aiacc
