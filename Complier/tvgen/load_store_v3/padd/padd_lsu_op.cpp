/**
 * @file padd_lsu_op.cpp
 * @brief 纯 Add（out = in0 + in1，fp16×8）的 LSU 多 stage 用例生成。
 *
 * 计算核时序直接复用 add bank4 phase-2（alpha_bank==4）已验证的固定路由：
 *   in0 → UR-R2 → RtoVR(VIN0_S) → VIN0 ┐
 *                                      ├→ FPADD → FPADD_D → VOUT0 → UVR_WDATA0 → UR-W0
 *   in1 → UR-R1 → RtoVR(VIN1_S) → VIN1 ┘
 * 所有 IQ 采用 bank4 相位的扁平 LOOP+INC 形式（每周期 NOP 填 startup，单条
 * LOOPS=tile_words-1 数据指令，JUMP 收尾），与 Mul/Add 在 FPGA/仿真上验证过的
 * 形态完全一致。
 */
#include "padd_lsu_op.h"

#include <algorithm>
#include <cstring>
#include <experimental/filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>

#include "../../app/fp16_utils.h"
#include "../../iq/modules/fpadd_iq.h"
#include "../../iq/modules/ur_iq.h"
#include "../../op/add/add_op_constants.h"
#include "../../op/add/ur_code_extractor.h"

namespace aiacc {
namespace lsu {
namespace {

namespace fs = std::experimental::filesystem;

// ---------------------------------------------------------------------------
// 常量
// ---------------------------------------------------------------------------
constexpr uint32_t kHeaderBits = 41;
constexpr uint32_t kUrBankDepth = 256;        // UR 单 bank 深度（word）
constexpr uint32_t kHbmWordsPerSmc = 65536;   // TB HBM 模型：65536 × 128bit = 1MB/SMC
constexpr uint32_t kMaxMultiStages = 512;     // TB MAX_MULTI_STAGES
constexpr uint8_t kPipeRegBroadcast = op::PIPE_REG_BROADCAST_VALID;  // 0x3f

// ---------------------------------------------------------------------------
// 微指令打包（语义与 add_op.cpp get_iq_files 完全一致：41bit header + code）
// ---------------------------------------------------------------------------
constexpr uint32_t kBitsEmbed = 3, kBitsEmbedEnd = 6, kBitsLoops = 10;
constexpr uint32_t kBitsCond = 7, kBitsDly = 3, kBitsInc = 4, kBitsIncEmbed = 6;

uint64_t serialize_header_bits(uint8_t vld, uint8_t jump, uint8_t embed, uint16_t loops,
                               uint8_t cond, uint8_t dly, uint8_t inc,
                               uint8_t embed_end_bits, uint8_t inc_embed_bits) {
    uint64_t bits = 0;
    uint32_t pos = 0;
    const uint8_t embed_end = (embed == 0) ? (embed_end_bits & ((1u << kBitsEmbedEnd) - 1u)) : 0u;
    const uint8_t inc_embed = (embed == 0) ? (inc_embed_bits & ((1u << kBitsIncEmbed) - 1u)) : 0u;
    bits |= (uint64_t)(inc_embed & ((1u << kBitsIncEmbed) - 1u)) << pos; pos += kBitsIncEmbed;
    bits |= (uint64_t)(inc & ((1u << kBitsInc) - 1u)) << pos; pos += kBitsInc;
    bits |= (uint64_t)(dly & ((1u << kBitsDly) - 1u)) << pos; pos += kBitsDly;
    bits |= (uint64_t)(cond & ((1u << kBitsCond) - 1u)) << pos; pos += kBitsCond;
    bits |= (uint64_t)(loops & ((1u << kBitsLoops) - 1u)) << pos; pos += kBitsLoops;
    bits |= (uint64_t)(embed_end & ((1u << kBitsEmbedEnd) - 1u)) << pos; pos += kBitsEmbedEnd;
    bits |= (uint64_t)(embed & ((1u << kBitsEmbed) - 1u)) << pos; pos += kBitsEmbed;
    bits |= (uint64_t)(jump & 1u) << pos; pos += 1;
    bits |= (uint64_t)(vld & 1u) << pos; pos += 1;
    return bits;
}

std::vector<uint8_t> make_instruction(uint8_t vld, uint8_t jump, uint8_t embed, uint16_t loops,
                                      uint8_t dly, uint8_t inc,
                                      uint64_t code, uint16_t code_bits) {
    const uint64_t header = serialize_header_bits(vld, jump, embed, loops, 0, dly, inc, 0, 0);
    const uint32_t total_bits = kHeaderBits + code_bits;
    const uint32_t num_bytes = (total_bits + 7u) / 8u;
    std::vector<uint8_t> bytes(num_bytes, 0);
    const unsigned __int128 inst =
        (static_cast<unsigned __int128>(header) << code_bits) |
        static_cast<unsigned __int128>(code);
    for (uint32_t i = 0; i < num_bytes; ++i) {
        const uint32_t shift = (num_bytes - 1u - i) * 8u;
        bytes[i] = static_cast<uint8_t>((inst >> shift) & 0xffu);
    }
    return bytes;
}

void append_inst(op::IqInstructionFile& file, uint8_t vld, uint8_t jump, uint16_t loops,
                 uint8_t dly, uint8_t inc, uint64_t code, uint16_t code_bits) {
    const auto inst = make_instruction(vld, jump, 0, loops, dly, inc, code, code_bits);
    file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
}

// bank4 相位形态：startup 每周期一条 vld=1 的空指令，然后一条扁平
// LOOPS=loops 数据指令，最后 JUMP 收尾。
void emit_flat_iq(op::IqInstructionFile& file, uint32_t startup_cycles,
                  uint16_t loops, uint8_t inc, uint64_t code, uint16_t code_bits) {
    for (uint32_t c = 0; c < startup_cycles; ++c) {
        append_inst(file, 1, 0, 0, 0, 0, 0, code_bits);   // 空转 NOP
    }
    append_inst(file, 1, 0, loops, 0, inc, code, code_bits);
    append_inst(file, 1, 1, 0, 0, 0, 0, code_bits);       // JUMP 结束标志
}

uint8_t rtovr_code(uint8_t input_select) {
    return static_cast<uint8_t>(((input_select & 0x3fu) << 1) | 1u);
}

// ---------------------------------------------------------------------------
// stage IQ 写出（与 add_lsu_op.cpp 的 write_stage_iqs 相同格式）
// ---------------------------------------------------------------------------
std::string stage_iq_name(const std::string& name) {
    if (name == "ldbaxi") return "ldb_axi";
    if (name == "stbaxi") return "stb_axi";
    return name;
}

void write_stage_iqs(const fs::path& stage_dir,
                     const std::vector<op::IqInstructionFile>& files) {
    struct Entry { uint32_t width_bits{0}; std::vector<uint8_t> data; };
    std::map<std::string, Entry> merged;
    for (const auto& file : files) {
        auto& entry = merged[stage_iq_name(file.para_iq_name)];
        if (entry.width_bits == 0) entry.width_bits = file.para_width_bits;
        if (entry.width_bits != file.para_width_bits) {
            throw std::runtime_error("IQ width mismatch in padd stage output");
        }
        entry.data.insert(entry.data.end(), file.para_data.begin(), file.para_data.end());
    }
    fs::create_directories(stage_dir);
    for (const auto& pair : merged) {
        std::ofstream output(stage_dir / ("iq_" + pair.first + ".hex"));
        if (!output) throw std::runtime_error("cannot write padd IQ stage");
        const uint32_t inst_bytes = (pair.second.width_bits + 7u) / 8u;
        const auto& data = pair.second.data;
        for (uint32_t off = 0; off < data.size(); off += inst_bytes) {
            for (uint32_t byte = 0; byte < inst_bytes; ++byte) {
                output << std::hex << std::setfill('0') << std::setw(2)
                       << static_cast<unsigned>(data[off + byte]);
            }
            output << '\n';
        }
    }
}

// ---------------------------------------------------------------------------
// HBM hex 写出：每行 16 字节，byte[15] 在前（与 write_hex_file/verify 约定一致）
// ---------------------------------------------------------------------------
void write_hex_file(const fs::path& path, const std::vector<uint8_t>& data) {
    if (data.size() % 16u != 0) throw std::runtime_error("hex file data not 16B aligned");
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot write " + path.string());
    for (size_t off = 0; off < data.size(); off += 16) {
        for (int i = 15; i >= 0; --i) {
            out << std::hex << std::setfill('0') << std::setw(2)
                << static_cast<unsigned>(data[off + i]);
        }
        out << '\n';
    }
}

void write_zero_bank(const fs::path& path, uint32_t words) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot write " + path.string());
    const std::string zero(32, '0');
    for (uint32_t i = 0; i < words; ++i) out << zero << '\n';
}

// fp16 逐元素加法（单舍入，与 HW FPADD 对齐）
uint16_t fp16_add_bits(uint16_t a, uint16_t b) {
    const float sum = app::float16_to_float32(a) + app::float16_to_float32(b);
    return app::float32_to_float16(sum);
}

// 把 8 个 fp16 按小端序压进 16 字节 word
void pack_fp16_word(const uint16_t* elems, uint8_t* word16) {
    for (int e = 0; e < 8; ++e) {
        word16[2 * e] = static_cast<uint8_t>(elems[e] & 0xffu);
        word16[2 * e + 1] = static_cast<uint8_t>((elems[e] >> 8) & 0xffu);
    }
}

} // namespace

// ---------------------------------------------------------------------------
// 计算核 IQ：每 tile 一份（各 tile 完全相同，UR 复用）
// ---------------------------------------------------------------------------
std::vector<op::IqInstructionFile> PaddLsuOp::generate_compute_iq_files() const {
    const uint16_t tile_words = desc_.output.word_count;
    if (tile_words == 0 || tile_words > kUrBankDepth) {
        throw std::runtime_error("padd tile_words must be in (0, 256]");
    }
    const uint8_t in0_bank = desc_.inputs.at("input").bank;
    const uint8_t in0_addr = static_cast<uint8_t>(desc_.inputs.at("input").word_offset);
    const uint8_t in1_bank = desc_.inputs.at("other").bank;
    const uint8_t in1_addr = static_cast<uint8_t>(desc_.inputs.at("other").word_offset);
    const uint8_t out_bank = desc_.output.bank;
    const uint8_t out_addr = static_cast<uint8_t>(desc_.output.word_offset);
    const uint16_t loops = static_cast<uint16_t>(tile_words - 1u);

    // ---- bank4 phase-2 时序表（已验证）----
    constexpr uint32_t CY_UR_READ = 0;
    constexpr uint32_t CY_RTOVR_VIN = 1;
    constexpr uint32_t CY_VIN_LATCH = 2;
    constexpr uint32_t CY_RTOVR_FPADD = 3;
    constexpr uint32_t CY_FPADD = 4;
    constexpr uint32_t CY_RTOVR_VOUT0 = 8;
    constexpr uint32_t CY_VOUT0_LATCH = 9;
    constexpr uint32_t CY_RTOVR_UWR0 = 10;
    constexpr uint32_t CY_UR_W0 = 11;

    // UR 读 CODE（17bit）：r2=in0，r1=in1
    iq::UrCru cru;
    cru.para_re[2] = true;
    cru.para_raddr[2].bank = in0_bank;
    cru.para_raddr[2].addr_word = in0_addr;
    const uint32_t ur_r2_code = op::extract_ur_read_port2_code(cru);
    iq::UrCru cru1;
    cru1.para_re[1] = true;
    cru1.para_raddr[1].bank = in1_bank;
    cru1.para_raddr[1].addr_word = in1_addr;
    const uint32_t ur_r1_code = op::extract_ur_read_port1_code(cru1);

    // UR 写 CODE（33bit）：w0=out
    iq::UrCru cruw;
    cruw.para_we[0] = true;
    cruw.para_waddr[0].bank = out_bank;
    cruw.para_waddr[0].addr_word = out_addr;
    cruw.para_wbe[0] = 0xffffu;
    const uint64_t ur_w0_code = op::extract_ur_write_port0_code(cruw);

    // FPADD 指令（10bit）：fp16 模式
    iq::FpAddCru fpadd_cru;
    fpadd_cru.para_inst_valid = true;
    fpadd_cru.para_mode_is_32b = false;
    fpadd_cru.para_update_st = false;
    fpadd_cru.para_smc_id_en = 31;
    const uint16_t fpadd_code = iq::FpAddIq::pack_cru_fpadd(fpadd_cru);

    std::vector<op::IqInstructionFile> files;

    op::IqInstructionFile ur_r1{17, "ur-r1", kHeaderBits + 17, {}};
    emit_flat_iq(ur_r1, CY_UR_READ, loops, 1, ur_r1_code, 17);
    files.push_back(std::move(ur_r1));

    op::IqInstructionFile ur_r2{18, "ur-r2", kHeaderBits + 17, {}};
    emit_flat_iq(ur_r2, CY_UR_READ, loops, 1, ur_r2_code, 17);
    files.push_back(std::move(ur_r2));

    // VIN0_S ← UR_RDATA_2 (in0)；VIN1_S ← UR_RDATA_1 (in1)
    op::IqInstructionFile rtovr14{28 + op::RTOVR_OUT_DVR_VIN0_S, "rtovr-14", kHeaderBits + 7, {}};
    emit_flat_iq(rtovr14, CY_RTOVR_VIN, loops, 0, rtovr_code(op::RTOVR_IN_UR_RDATA_2), 7);
    files.push_back(std::move(rtovr14));

    op::IqInstructionFile rtovr15{28 + op::RTOVR_OUT_DVR_VIN1_S, "rtovr-15", kHeaderBits + 7, {}};
    emit_flat_iq(rtovr15, CY_RTOVR_VIN, loops, 0, rtovr_code(op::RTOVR_IN_UR_RDATA_1), 7);
    files.push_back(std::move(rtovr15));

    op::IqInstructionFile vin0{op::SMI_IQ_VIN0, "68_vin0", kHeaderBits + 7, {}};
    emit_flat_iq(vin0, CY_VIN_LATCH, loops, 0, kPipeRegBroadcast, 7);
    files.push_back(std::move(vin0));

    op::IqInstructionFile vin1{op::SMI_IQ_VIN1, "69_vin1", kHeaderBits + 7, {}};
    emit_flat_iq(vin1, CY_VIN_LATCH, loops, 0, kPipeRegBroadcast, 7);
    files.push_back(std::move(vin1));

    // FPADD_S0 ← VIN0_D；FPADD_S1 ← VIN1_D
    op::IqInstructionFile rtovr5{28 + op::RTOVR_OUT_DVR_FPADD_S0, "rtovr-5", kHeaderBits + 7, {}};
    emit_flat_iq(rtovr5, CY_RTOVR_FPADD, loops, 0, rtovr_code(op::RTOVR_IN_DR_VIN0_D), 7);
    files.push_back(std::move(rtovr5));

    op::IqInstructionFile rtovr6{28 + op::RTOVR_OUT_DVR_FPADD_S1, "rtovr-6", kHeaderBits + 7, {}};
    emit_flat_iq(rtovr6, CY_RTOVR_FPADD, loops, 0, rtovr_code(op::RTOVR_IN_DR_VIN1_D), 7);
    files.push_back(std::move(rtovr6));

    op::IqInstructionFile fpadd{8, "fpadd", kHeaderBits + 10, {}};
    emit_flat_iq(fpadd, CY_FPADD, loops, 0, fpadd_code, 10);
    files.push_back(std::move(fpadd));

    // VOUT0_S ← FPADD_D；UVR_WDATA0 ← VOUT0_D
    op::IqInstructionFile rtovr16{28 + op::RTOVR_OUT_DVR_VOUT0_S, "rtovr-16", kHeaderBits + 7, {}};
    emit_flat_iq(rtovr16, CY_RTOVR_VOUT0, loops, 0, rtovr_code(op::RTOVR_IN_DR_FPADD_D), 7);
    files.push_back(std::move(rtovr16));

    op::IqInstructionFile vout0{op::SMI_IQ_VOUT0, "70_vout0", kHeaderBits + 7, {}};
    emit_flat_iq(vout0, CY_VOUT0_LATCH, loops, 0, kPipeRegBroadcast, 7);
    files.push_back(std::move(vout0));

    op::IqInstructionFile rtovr35{28 + op::RTOVR_OUT_UVR_WDATA_0, "rtovr-35", kHeaderBits + 7, {}};
    emit_flat_iq(rtovr35, CY_RTOVR_UWR0, loops, 0, rtovr_code(op::RTOVR_IN_DR_VOUT0_D), 7);
    files.push_back(std::move(rtovr35));

    op::IqInstructionFile ur_w0{20, "ur-w0", kHeaderBits + 33, {}};
    emit_flat_iq(ur_w0, CY_UR_W0, loops, 1, ur_w0_code, 33);
    files.push_back(std::move(ur_w0));

    return files;
}

// ---------------------------------------------------------------------------
// 基类接口：单 tile golden（标准流程用；padd 的全量 golden 在 assemble 里写）
// ---------------------------------------------------------------------------
void PaddLsuOp::generate_golden_for_smc(
    uint8_t /*smc_id*/,
    const std::map<std::string, std::vector<uint8_t>>& input_datas,
    std::vector<uint8_t>& golden_out) const {
    const auto in0_it = input_datas.find("input");
    const auto in1_it = input_datas.find("other");
    if (in0_it == input_datas.end() || in1_it == input_datas.end()) {
        golden_out.clear();
        return;
    }
    const uint32_t num = static_cast<uint32_t>(
        std::min(in0_it->second.size(), in1_it->second.size()) / sizeof(uint16_t));
    golden_out.resize(num * sizeof(uint16_t));
    for (uint32_t i = 0; i < num; ++i) {
        uint16_t a = 0, b = 0;
        std::memcpy(&a, in0_it->second.data() + i * 2, 2);
        std::memcpy(&b, in1_it->second.data() + i * 2, 2);
        const uint16_t r = fp16_add_bits(a, b);
        std::memcpy(golden_out.data() + i * 2, &r, 2);
    }
}

// ---------------------------------------------------------------------------
// 主入口：生成完整多 stage 用例
// ---------------------------------------------------------------------------
bool PaddLsuOp::assemble_padd_case(const PaddCaseSpec& spec) {
    if (spec.in0_bits == nullptr || spec.in1_bits == nullptr) {
        throw std::runtime_error("padd spec missing tensor data");
    }
    const uint16_t tw = spec.tile_words;
    const uint32_t tiles = spec.tiles_per_smc;
    if (tiles == 0 || tw == 0 || tw > kUrBankDepth) {
        throw std::runtime_error("padd: invalid tile shape");
    }
    if (3 * tiles > kMaxMultiStages) {
        throw std::runtime_error("padd: stage count exceeds TB MAX_MULTI_STAGES=512");
    }
    const uint32_t run_words = tiles * tw;  // 本 run 每 SMC 的 in0/out word 数
    if (spec.run_word_offset + run_words > spec.words_per_smc_total) {
        throw std::runtime_error("padd: run range exceeds per-SMC total");
    }
    const uint32_t in1_words = spec.in1_hbm_words != 0
        ? spec.in1_hbm_words
        : (spec.in1_cycle_words != 0 ? spec.in1_cycle_words : run_words);
    // 广播时每 tile 的 in1 读取窗口 [(j*tw)%cycle, +tw) 必须落在填充区内
    if (spec.in1_cycle_words != 0) {
        const uint64_t last_base =
            (static_cast<uint64_t>(tiles - 1) * tw) % spec.in1_cycle_words;
        if (last_base + tw > in1_words) {
            throw std::runtime_error("padd: in1 window exceeds filled HBM region");
        }
    }
    // HBM 容量检查（TB 每 SMC 1MB 窗口）
    const uint64_t in0_end = spec.in0_base + static_cast<uint64_t>(run_words) * 16u;
    const uint64_t in1_end = spec.in1_base + static_cast<uint64_t>(in1_words) * 16u;
    const uint64_t out_end = spec.out_base + static_cast<uint64_t>(run_words) * 16u;
    if (in0_end > kHbmWordsPerSmc * 16u || in1_end > kHbmWordsPerSmc * 16u ||
        out_end > kHbmWordsPerSmc * 16u) {
        throw std::runtime_error("padd: HBM layout exceeds 1MB per-SMC window");
    }

    // LSU 描述（驱动 append_bulk_* 与 compute IQ）
    LsuComputeDesc desc;
    desc.inputs["input"] = {0, 0, tw};
    desc.inputs["other"] = {1, 0, tw};
    desc.output = {3, 0, tw};
    desc.num_smc = 8;
    desc.smc_id_en = 7;
    desc.bulk_mode = true;
    set_compute_desc(desc);

    const auto compute_iqs = generate_compute_iq_files();

    // ---- stage：每 tile 3 个（load / compute / store）----
    const fs::path stage_root = fs::path(cfg_.case_root) / "smi_iq_inst";
    fs::remove_all(stage_root);
    for (uint32_t j = 0; j < tiles; ++j) {
        std::vector<op::IqInstructionFile> loads;
        append_bulk_load(loads, 0, 0, tw,
                         spec.in0_base + static_cast<uint64_t>(j) * tw * 16u);
        const uint64_t in1_seg = spec.in1_cycle_words != 0
            ? (static_cast<uint64_t>(j) * tw) % spec.in1_cycle_words
            : static_cast<uint64_t>(j) * tw;
        append_bulk_load(loads, 1, 0, tw,
                         spec.in1_base + in1_seg * 16u);
        std::vector<op::IqInstructionFile> stores;
        append_bulk_store(stores, 3, 0, tw,
                          spec.out_base + static_cast<uint64_t>(j) * tw * 16u);
        const std::string base = "stage_" + std::to_string(3 * j);
        write_stage_iqs(stage_root / base, loads);
        write_stage_iqs(stage_root / ("stage_" + std::to_string(3 * j + 1)), compute_iqs);
        write_stage_iqs(stage_root / ("stage_" + std::to_string(3 * j + 2)), stores);
    }

    // ---- 每 SMC：UR 清零 bank、HBM 镜像、golden ----
    std::vector<uint8_t> last_tile_golden;  // UR 比对用（末 tile 的 tw 个 word）
    for (uint8_t smc = 0; smc < desc.num_smc; ++smc) {
        const fs::path smc_dir = fs::path(cfg_.case_root) / ("smc_" + std::to_string(smc));
        fs::create_directories(smc_dir / "ur_data");
        fs::create_directories(smc_dir / "output_bank");
        for (int b = 0; b < 8; ++b) {
            write_zero_bank(smc_dir / "ur_data" / ("bank" + std::to_string(b) + ".hex"),
                            kUrBankDepth);
        }

        // 本 SMC 的全局 word 起点（in0/out 分布：SMC k 连续拥有
        // [k*words_per_smc_total, (k+1)*words_per_smc_total)）
        const uint64_t smc_word0 =
            static_cast<uint64_t>(smc) * spec.words_per_smc_total + spec.run_word_offset;

        // HBM 镜像（65536 word，未用区域保持 0）
        std::vector<uint8_t> hbm(kHbmWordsPerSmc * 16u, 0);
        uint8_t word16[16];
        for (uint32_t w = 0; w < run_words; ++w) {
            const uint64_t gw = smc_word0 + w;
            pack_fp16_word(spec.in0_bits->data() + gw * 8u, word16);
            std::memcpy(hbm.data() + spec.in0_base + static_cast<uint64_t>(w) * 16u,
                        word16, 16);
        }
        for (uint32_t w = 0; w < in1_words; ++w) {
            // 广播：周期模式复制填充（w % cycle；cycle==in1_words 时恒等于 w，
            // 行为与任务1 完全一致）；elementwise：与 in0 相同的 SMC 连续分布。
            const uint64_t gw1 = spec.in1_cycle_words != 0
                ? (w % spec.in1_cycle_words) : (smc_word0 + w);
            pack_fp16_word(spec.in1_bits->data() + gw1 * 8u, word16);
            std::memcpy(hbm.data() + spec.in1_base + static_cast<uint64_t>(w) * 16u,
                        word16, 16);
        }
        write_hex_file(cfg_.hbm_init_dir + "/memory_init" + std::to_string(smc + 1) + ".hex",
                       hbm);

        // 全量 golden（DDR 比对用）
        std::vector<uint8_t> golden(run_words * 16u, 0);
        for (uint32_t w = 0; w < run_words; ++w) {
            const uint64_t gw = smc_word0 + w;
            const uint64_t gw1 = spec.in1_cycle_words != 0
                ? (gw % spec.in1_cycle_words) : gw;
            uint16_t out_elems[8];
            for (int e = 0; e < 8; ++e) {
                out_elems[e] = fp16_add_bits((*spec.in0_bits)[gw * 8u + e],
                                             (*spec.in1_bits)[gw1 * 8u + e]);
            }
            pack_fp16_word(out_elems, golden.data() + static_cast<uint64_t>(w) * 16u);
        }
        write_hex_file(smc_dir / "output_bank" / "golden_full.hex", golden);

        // UR 比对用 golden：末 tile 的 tw 个 word（仿真结束时 UR bank3 的驻留内容）
        std::vector<uint8_t> tail(golden.end() - static_cast<uint64_t>(tw) * 16u,
                                  golden.end());
        write_hex_file(smc_dir / "output_bank" / "bank3_final.hex", tail);
    }

    // ---- meta_v3.json ----
    {
        std::ofstream mf(fs::path(cfg_.case_root) / "meta_v3.json");
        if (!mf) throw std::runtime_error("cannot write meta_v3.json");
        mf << "{\n";
        mf << "  \"op\": \"padd\",\n";
        mf << "  \"num_smc\": " << static_cast<int>(desc.num_smc) << ",\n";
        mf << "  \"out_bank\": 3,\n";
        mf << "  \"out_words\": " << run_words << ",\n";
        mf << "  \"store_byte_base\": " << spec.out_base << ",\n";
        mf << "  \"word_bytes\": 16,\n";
        mf << "  \"golden_file\": \"output_bank/golden_full.hex\",\n";
        mf << "  \"inputs\": [\n";
        mf << "    {\"name\": \"input\", \"byte_base\": " << spec.in0_base
           << ", \"words\": " << run_words << ", \"word_offset\": 0},\n";
        mf << "    {\"name\": \"other\", \"byte_base\": " << spec.in1_base
           << ", \"words\": " << in1_words << ", \"word_offset\": 0}\n";
        mf << "  ]\n";
        mf << "}\n";
    }

    std::cout << "[padd] case: " << cfg_.case_root
              << " tiles/smc=" << tiles << " stages=" << (3 * tiles)
              << " in0@0x" << std::hex << spec.in0_base
              << " in1@0x" << spec.in1_base
              << " out@0x" << spec.out_base << std::dec
              << " in1_cycle_words=" << spec.in1_cycle_words
              << " run_word_offset=" << spec.run_word_offset << "\n";
    return true;
}

} // namespace lsu
} // namespace aiacc
