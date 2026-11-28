#include "mul_lsu_op.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>

#include "../../app/fp16_utils.h"

namespace aiacc {
namespace lsu {

namespace {

// ---- 确定性种子混合: 数据只依赖 (seed, 全局tile号/行号, 流类别) ----
// HBM 预置与期望模型从同一 (seed, idx, kind) 推导同一份数据, 保证自洽;
// 换 shard(MUL_BASE_TILE)重生成时, 同一全局 tile 的数据不变。
uint32_t mix_seed(uint32_t seed, uint32_t idx, uint32_t kind) {
    uint64_t s = static_cast<uint64_t>(seed) * 0x9E3779B97F4A7C15ULL;
    s ^= static_cast<uint64_t>(idx) * 0xBF58476D1CE4E5B9ULL;
    s ^= static_cast<uint64_t>(kind) * 0x94D049BB133111EBULL;
    return static_cast<uint32_t>(s >> 32);
}

// FP16 随机数: 尾数[1,2)×2^E, E∈[-6,4], 随机符号。
// 数值域 |v|∈[2^-6,2^5), 乘积 |ab|∈[2^-12,2^10) 均为 FP16 规格化数,
// 避开 denorm / overflow / 下溢舍入边界, 便于首片 bring-up 定位问题。
uint16_t fp16_rand_normal(std::mt19937& rng) {
    std::uniform_real_distribution<float> mant(1.0f, 2.0f);
    std::uniform_int_distribution<int> expo(-6, 4);
    std::uniform_int_distribution<int> sgn(0, 1);
    const float v = mant(rng) * std::pow(2.0f, static_cast<float>(expo(rng)));
    return app::float32_to_float16(sgn(rng) ? -v : v);
}

} // namespace

// ==========================================
// MulCaseSpec: 环境变量解析 + 形状推导
// ==========================================
bool MulCaseSpec::from_env(MulCaseSpec& spec, std::string& err) {
    spec = MulCaseSpec{};   // 默认 case_id=0(经典 multistage 模式)

    const char* case_env = std::getenv("MUL_CASE");
    if (!case_env || !*case_env) return true;   // 未设 → 经典模式

    const long c = std::atol(case_env);
    if (c < 1 || c > 8) {
        err = "MUL_CASE 必须是 1..8";
        return false;
    }
    spec.case_id = static_cast<uint8_t>(c);

    if (const char* dt = std::getenv("MUL_DTYPE")) {
        if (std::string(dt) == "fp32") {
            err = "fp32 调试请用经典模式(不设 MUL_CASE)";
            return false;
        }
    }

    // ---- 8 形状预设(元素数; FP16) ----
    struct Preset {
        uint64_t total;
        uint64_t row;      // 0 = 无行语义
        uint32_t block;    // BCAST: 每 other 块元素数
        Mode mode;
    };
    static const Preset PRESETS[] = {
        /* [0] 占位 */ {0, 0, 0, FLAT_TILE},
        /* 1: 1x256x11008 × 1x256x11008 */ {256ull * 11008ull, 0, 0, FLAT_TILE},
        /* 2: 1x1x11008   × 1x1x11008   */ {11008ull, 0, 0, FLAT_TILE},
        /* 3: 1x256x4096  × 1x256x1     */ {256ull * 4096ull, 4096, 0, SCALAR},
        /* 4: 1x256x4096  × 1x1x4096    */ {256ull * 4096ull, 4096, 0, FLAT_ROW},
        /* 5: 1x1x4096    × 1x1x1       */ {4096ull, 4096, 0, SCALAR},
        /* 6: 1x1x4096    × 1x1x4096    */ {4096ull, 0, 0, FLAT_TILE},
        /* 7: 1x256x32x128 × 1x256x1x128*/ {256ull * 32ull * 128ull, 32ull * 128ull, 128, BCAST},
        /* 8: 1x1x32x128  × 1x1x1x128   */ {32ull * 128ull, 32ull * 128ull, 128, BCAST},
    };
    const Preset& p = PRESETS[c];
    spec.mode = p.mode;
    spec.total_elems = p.total;
    spec.row_elems = p.row;
    spec.block_elems = p.block;

    // ---- 推导 word / tile 布局 ----
    const uint32_t epw = spec.elems_per_word();          // FP16 = 8
    spec.tile_words = 256;                               // 满 bank; >CHUNK=128 自动拆 2 条子指令
    if (spec.total_elems % epw) {
        err = "total_elems 不是 elems_per_word 整数倍";
        return false;
    }
    spec.real_words = spec.total_elems / epw;
    spec.total_tiles = static_cast<uint32_t>(
        (spec.real_words + spec.tile_words - 1) / spec.tile_words);

    switch (spec.mode) {
        case SCALAR:  spec.other_words = 2;   break;     // word0=标量×8 lane, word1=运输填充
        case BCAST:   spec.other_words = static_cast<uint16_t>(spec.block_elems / epw); break;
        default:      spec.other_words = spec.tile_words; break;
    }
    spec.bcast_period = spec.is_bcast() ? spec.other_words : 0;
    spec.tiles_per_row = spec.row_elems
        ? static_cast<uint32_t>((spec.row_elems / epw) / spec.tile_words)
        : 0;

    // ---- fail-fast 约束 ----
    if (spec.other_words < 2) {
        err = "other_words < 2 (LDBAXI 无法完成 1 拍传输)";
        return false;
    }
    if (spec.bcast_period && spec.tile_words % spec.bcast_period) {
        err = "bcast_period 须整除 tile_words";
        return false;
    }
    if (spec.row_elems && ((spec.row_elems / epw) % spec.tile_words)) {
        err = "行 word 数须为 tile_words 整数倍";
        return false;
    }
    if (spec.is_bcast() && spec.row_elems % spec.block_elems) {
        err = "row_elems 须为 block_elems 整数倍";
        return false;
    }

    // ---- 每 SMC tile 数 M 与分片起点 ----
    spec.tiles_per_sim = std::min<uint32_t>(
        64, std::max<uint32_t>(1, (spec.total_tiles + 7) / 8));
    if (const char* e = std::getenv("MUL_TILES_PER_SIM")) {
        const long v = std::atol(e);
        // 上限 256: M 不进任何指令位域(assemble_full_case_resident 只是
        // j 循环, stage=3M), 64 只是 RTL 仿真时长的保守默认值。case1
        // 单 pass 盖满 1376 tile 需 M=172 (=ceil(1376/8), 8*172=1376)。
        if (v < 1 || v > 256) {
            err = "MUL_TILES_PER_SIM 超出 1..256";
            return false;
        }
        spec.tiles_per_sim = static_cast<uint32_t>(v);
    }
    if (const char* e = std::getenv("MUL_BASE_TILE")) {
        const long v = std::atol(e);
        if (v < 0 || static_cast<uint32_t>(v) >= spec.total_tiles) {
            err = "MUL_BASE_TILE 超出 [0, total_tiles)";
            return false;
        }
        spec.base_tile = static_cast<uint32_t>(v);
    }

    // ---- 固定地址模式(推理 demo): 任一 MUL_*_BASE 设置即启用 ----
    // gr_base 语义 = host 全局地址(SMC0 id=0 无 interleave 修正)。
    {
        bool any = false;
        auto parse_base = [&](const char* name, uint64_t& dst) -> bool {
            const char* e = std::getenv(name);
            if (!e) return true;
            char* end = nullptr;
            const uint64_t v = std::strtoull(e, &end, 0);
            if (end == e || *end != '\0') {
                err = std::string(name) + " 非法(支持 0x 前缀十六进制)";
                return false;
            }
            dst = v;
            any = true;
            return true;
        };
        if (!parse_base("MUL_IN_BASE", spec.in_base) ||
            !parse_base("MUL_OTH_BASE", spec.oth_base) ||
            !parse_base("MUL_OUT_BASE", spec.out_base)) {
            return false;
        }
        spec.use_fixed_addr = any;
        if (spec.use_fixed_addr) {
            // MUL_FIXED_SMC: 8(默认, intlv=切片跨度的 8-SMC 并行) 或
            // 1(单 SMC0, gr_base 即全局地址, 调试/最小闭环用)
            if (const char* e = std::getenv("MUL_FIXED_SMC")) {
                const long v = std::atol(e);
                if (v == 1)      spec.fixed_smc8 = false;
                else if (v == 8) spec.fixed_smc8 = true;
                else {
                    err = "MUL_FIXED_SMC 只接受 1 或 8";
                    return false;
                }
            }
            // 段内 256B 子 burst 骑跨 4K 边界的教训(case5): 基址一律 4KB 对齐
            if ((spec.in_base | spec.oth_base | spec.out_base) & 0xFFF) {
                err = "固定地址须 4KB 对齐(0x1000 倍数)";
                return false;
            }
            // 各区(按全形状 span)不得跨 256MB 窗口边界(跨窗 = 跨入别的
            // SMC 窗口, host 地址即失真; 超界请用 MUL_BASE_TILE 分片)
            const uint64_t tile_bytes =
                static_cast<uint64_t>(spec.tile_words) * 16u;
            const uint64_t oth_segs = (spec.mode == FLAT_ROW)
                ? spec.tiles_per_row : spec.total_tiles;
            const struct { uint64_t base; uint64_t span; const char* name; } REGS[] = {
                { spec.in_base,  static_cast<uint64_t>(spec.total_tiles) * tile_bytes,              "input"  },
                { spec.oth_base, oth_segs * spec.other_words * 16ull,                               "other"  },
                { spec.out_base, static_cast<uint64_t>(spec.total_tiles) * tile_bytes,              "output" },
            };
            for (const auto& r : REGS) {
                if (r.span == 0) continue;
                if ((r.base & ~0x0FFFFFFFULL) !=
                    ((r.base + r.span - 1) & ~0x0FFFFFFFULL)) {
                    err = std::string(r.name) + " 区跨 256MB 窗口边界(请分片: MUL_BASE_TILE)";
                    return false;
                }
            }
        }
    }

    // FLAT_ROW 共享 other 区(段 = 行内第几 tile), 要求 gt%tiles_per_row == j%other_cycle,
    // 即 (base + smc*M) 须按 tiles_per_row 对齐。
    if (spec.mode == FLAT_ROW && spec.tiles_per_row > 0) {
        if (spec.base_tile % spec.tiles_per_row ||
            spec.tiles_per_sim % spec.tiles_per_row) {
            err = "FLAT_ROW 分片须按 tiles_per_row 对齐 (MUL_BASE_TILE / MUL_TILES_PER_SIM)";
            return false;
        }
    }

    // other 共享周期: FLAT_ROW 每 tiles_per_row 个 tile 共享一行 in1, 其余每 tile 一段
    spec.other_cycle = (spec.mode == FLAT_ROW)
        ? spec.tiles_per_row
        : spec.tiles_per_sim;
    return true;
}

// ==========================================
// 经典 multistage 路径(以下两个函数保持原样)
// ==========================================
LsuComputeDesc MulLsuOp::default_compute_desc() {
    // 元素行数可用环境变量 LSU_WC 覆盖（默认 255），便于用质数等验证 bulk 通用性
    uint16_t wc = 255;
    if (const char* e = std::getenv("LSU_WC")) {
        int v = std::atoi(e);
        if (v > 0 && v <= 255) wc = static_cast<uint16_t>(v);
    }
    LsuComputeDesc d;
    d.inputs["input"] = {0, 0, wc};
    d.inputs["other"] = {1, 0, wc};
    d.output = {3, 0, wc};
    d.num_smc = 8;
    d.smc_id_en = 7;
    d.gr_intlv_addr = 0x10000000ULL;
    d.bulk_mode = true;   // LDB 用 ur_wr_line_cnt 一条搬完；LDBAXI 16拍主体+余数
    return d;
}

// MUL_CASE 流程 desc: 与经典版同 bank 分配, word 数来自 spec
LsuComputeDesc MulLsuOp::case_compute_desc(const MulCaseSpec& spec) {
    LsuComputeDesc d;
    d.inputs["input"] = {0, 0, spec.tile_words};
    d.inputs["other"] = {1, 0, spec.other_words};
    d.output = {3, 0, spec.tile_words};
    // 固定地址模式两种拓扑(见 MulCaseSpec 注释):
    //   切片(默认)= 8 SMC 全员, 各扫全局张量的 1/8 切片(intlv=切片跨度);
    //   单 SMC0   = 只 id=0 执行(零偏移, gr_base 即全局地址)。
    const bool single = spec.use_fixed_addr && !spec.fixed_smc8;
    d.num_smc   = single ? 1 : 8;
    d.smc_id_en = single ? 0 : 7;
    d.gr_intlv_addr = 0x10000000ULL;
    d.bulk_mode = true;
    return d;
}

std::vector<op::IqInstructionFile> MulLsuOp::generate_compute_iq_files() const {
    op::MulOpParams params;
    params.para_n = 1;
    params.para_c = 1;
    params.para_h = 1;
    params.para_w = desc_.output.word_count * 4;
    params.para_dtype = op::MulDataType::FP32;

    if (spec_.case_id != 0) {
        // MUL_CASE 流程: FP16, para_w = tile 内元素数;
        // other 读口按模式启用 scalar_repeat(同地址 LOOP)或
        // bcast_period(两级 EMBED 回绕), 与 lnorm_rsqrt_* / rotary 同款机制。
        params.para_dtype = spec_.dtype;
        params.para_w = desc_.output.word_count * spec_.elems_per_word();
        if (spec_.is_scalar()) params.para_other_scalar_repeat = true;
        if (spec_.is_bcast())  params.para_other_bcast_period = spec_.bcast_period;
    }

    auto it_input = desc_.inputs.find("input");
    auto it_other = desc_.inputs.find("other");
    if (it_input != desc_.inputs.end()) {
        params.para_input_bank = it_input->second.bank;
        params.para_input_addr = static_cast<uint8_t>(it_input->second.word_offset);
    }
    if (it_other != desc_.inputs.end()) {
        params.para_other_bank = it_other->second.bank;
        params.para_other_addr = static_cast<uint8_t>(it_other->second.word_offset);
    }
    params.para_output_bank = desc_.output.bank;
    params.para_output_addr = static_cast<uint8_t>(desc_.output.word_offset);

    // RTL 流程走 VIN/VOUT 直通：UR 读数据经 VIN0/VIN1 进 FPMUL，乘积经
    // VOUT0 回 UR 写口（与 sub 算子相同的数据通路）。FPGA 稀疏 RtoVR
    // 路由表下 UR_RDATA 只能路由进 VIN、计算结果只能经 VOUT0 出来，
    // 直连路由只在全交叉开关的仿真环境里可用。
    // 可用环境变量 MUL_VIN_VOUT=0 关闭以回到直连路由（调试用）。
    params.para_use_vin_vout = true;
    if (const char* e = std::getenv("MUL_VIN_VOUT")) {
        params.para_use_vin_vout = (std::atoi(e) != 0);
    }

    op::MulOp mul_op;
    auto insts = mul_op.compile(params);
    return insts.get_iq_files();
}

void MulLsuOp::generate_golden_for_smc(
    uint8_t /*smc_id*/,
    const std::map<std::string, std::vector<uint8_t>>& input_datas,
    std::vector<uint8_t>& golden_out) const {

    auto it_inp = input_datas.find("input");
    auto it_oth = input_datas.find("other");
    if (it_inp == input_datas.end() || it_oth == input_datas.end()) {
        golden_out.clear();
        return;
    }
    const auto& inp = it_inp->second;
    const auto& oth = it_oth->second;

    uint32_t num_fp32 = static_cast<uint32_t>(inp.size()) / 4;
    if (oth.size() / 4 < num_fp32) {
        num_fp32 = static_cast<uint32_t>(oth.size()) / 4;
    }

    golden_out.resize(num_fp32 * 4);

    for (uint32_t i = 0; i < num_fp32; ++i) {
        uint32_t a_bits = 0, b_bits = 0;
        std::memcpy(&a_bits, &inp[i * 4], 4);
        std::memcpy(&b_bits, &oth[i * 4], 4);

        float a, b;
        std::memcpy(&a, &a_bits, 4);
        std::memcpy(&b, &b_bits, 4);

        float result = a * b;

        uint32_t r_bits;
        std::memcpy(&r_bits, &result, 4);
        golden_out[i * 4 + 0] = static_cast<uint8_t>(r_bits & 0xFF);
        golden_out[i * 4 + 1] = static_cast<uint8_t>((r_bits >> 8) & 0xFF);
        golden_out[i * 4 + 2] = static_cast<uint8_t>((r_bits >> 16) & 0xFF);
        golden_out[i * 4 + 3] = static_cast<uint8_t>((r_bits >> 24) & 0xFF);
    }
}

// ==========================================
// MUL_CASE 流程: 确定性数据源(HBM 预置与期望模型共用)
// ==========================================
void MulLsuOp::tile_input_lanes(uint32_t gt, uint32_t seed,
                                std::vector<uint16_t>& lanes) const {
    const uint32_t epw = spec_.elems_per_word();
    lanes.assign(static_cast<size_t>(spec_.tile_words) * epw, 0);
    if (gt >= spec_.total_tiles) return;

    std::mt19937 rng(mix_seed(seed, gt, 1));
    const uint64_t base_word = static_cast<uint64_t>(gt) * spec_.tile_words;
    for (uint32_t w = 0; w < spec_.tile_words; ++w) {
        if (base_word + w >= spec_.real_words) break;   // 尾 tile 补零(case 2)
        for (uint32_t l = 0; l < epw; ++l) {
            lanes[static_cast<size_t>(w) * epw + l] = fp16_rand_normal(rng);
        }
    }
}

uint16_t MulLsuOp::row_scalar_bits(uint32_t row, uint32_t seed) const {
    std::mt19937 rng(mix_seed(seed, row, 3));
    return fp16_rand_normal(rng);
}

void MulLsuOp::row_block_lanes(uint32_t row, uint32_t seed,
                               std::vector<uint16_t>& lanes) const {
    lanes.assign(spec_.block_elems, 0);
    std::mt19937 rng(mix_seed(seed, row, 4));
    for (size_t i = 0; i < lanes.size(); ++i) {
        lanes[i] = fp16_rand_normal(rng);
    }
}

void MulLsuOp::in1_full_lanes(uint32_t seed, std::vector<uint16_t>& lanes) const {
    lanes.assign(static_cast<size_t>(spec_.row_elems), 0);
    std::mt19937 rng(mix_seed(seed, 0, 5));   // in1 全局只有一份
    for (size_t i = 0; i < lanes.size(); ++i) {
        lanes[i] = fp16_rand_normal(rng);
    }
}

void MulLsuOp::other_segment_lanes(uint32_t gt, uint32_t seed,
                                   std::vector<uint16_t>& lanes) const {
    const uint32_t epw = spec_.elems_per_word();
    lanes.assign(static_cast<size_t>(spec_.other_words) * epw, 0);
    if (gt >= spec_.total_tiles) return;

    if (spec_.is_scalar()) {
        // word0 = 行标量 ×8 lane 复制; word1 = LDBAXI 运输填充
        // (与 lnorm_rsqrt_bcast 的单拍 workaround 同款布局)
        const uint16_t s = row_scalar_bits(gt / spec_.tiles_per_row, seed);
        for (uint32_t l = 0; l < epw; ++l) lanes[l] = s;
        return;
    }
    if (spec_.is_bcast()) {
        // 行块(block_elems 个元素 = other_words 个 word), 片上按 bcast_period 复读
        row_block_lanes(gt / spec_.tiles_per_row, seed, lanes);
        return;
    }
    if (spec_.mode == MulCaseSpec::FLAT_ROW) {
        // in1 只存一份(row_elems 元素); 本 tile 取行内第 (gt%tiles_per_row) 段
        std::vector<uint16_t> full;
        in1_full_lanes(seed, full);
        const size_t off = static_cast<size_t>(gt % spec_.tiles_per_row) *
                           spec_.tile_words * epw;
        std::copy(full.begin() + off, full.begin() + off + lanes.size(),
                  lanes.begin());
        return;
    }
    // FLAT_TILE: other 与 input 同形的独立随机流(尾 tile 同样补零)
    std::mt19937 rng(mix_seed(seed, gt, 2));
    const uint64_t base_word = static_cast<uint64_t>(gt) * spec_.tile_words;
    for (uint32_t w = 0; w < spec_.other_words; ++w) {
        if (base_word + w >= spec_.real_words) break;
        for (uint32_t l = 0; l < epw; ++l) {
            lanes[static_cast<size_t>(w) * epw + l] = fp16_rand_normal(rng);
        }
    }
}

void MulLsuOp::tile_other_lanes(uint32_t gt, uint32_t seed,
                                std::vector<uint16_t>& lanes) const {
    const uint32_t epw = spec_.elems_per_word();
    std::vector<uint16_t> seg;
    other_segment_lanes(gt, seed, seg);
    lanes.assign(static_cast<size_t>(spec_.tile_words) * epw, 0);
    if (gt >= spec_.total_tiles) return;

    // 按 compute 侧取数映射把 other 段展开成整 tile(等价于片上复读)
    for (uint32_t w = 0; w < spec_.tile_words; ++w) {
        const uint32_t sw = other_word(w);
        for (uint32_t l = 0; l < epw; ++l) {
            lanes[static_cast<size_t>(w) * epw + l] =
                seg[static_cast<size_t>(sw) * epw + l];
        }
    }
}

void MulLsuOp::tile_expected_bytes(uint32_t gt, uint32_t seed,
                                   std::vector<uint8_t>& out) const {
    const uint32_t epw = spec_.elems_per_word();
    std::vector<uint16_t> in_lanes, oth_lanes;
    tile_input_lanes(gt, seed, in_lanes);
    tile_other_lanes(gt, seed, oth_lanes);

    out.assign(static_cast<size_t>(spec_.tile_words) * 16u, 0);
    if (gt >= spec_.total_tiles) return;

    // RTL FPMUL 语义(非 IEEE): 零/denorm/最小规格化输入 → 符号异或的带符号零
    for (uint32_t w = 0; w < spec_.tile_words; ++w) {
        for (uint32_t l = 0; l < epw; ++l) {
            const size_t il = static_cast<size_t>(w) * epw + l;
            const uint16_t r = app::fp16_mul_like_rtl_non_ieee(in_lanes[il], oth_lanes[il]);
            app::write_u16_le(out, il * 2u, r);
        }
    }
}

// ==========================================
// MUL_CASE 流程: resident 布局 HBM 预置
// ==========================================
void MulLsuOp::generate_hbm_data(uint8_t smc_id, uint32_t seed,
                                 std::vector<uint8_t>& hbm_bytes) const {
    if (spec_.case_id == 0) {
        LsuOpBase::generate_hbm_data(smc_id, seed, hbm_bytes);   // 经典模式不经过此处
        return;
    }

    const uint32_t M = spec_.tiles_per_sim;
    const uint32_t tw = spec_.tile_words;
    const uint32_t other_region_words = spec_.other_region_words();   // 256W 对齐
    // 与 assemble_full_case_resident 同布局: [input区 | other区 | output区(留0)]
    const uint64_t oth_base_b = static_cast<uint64_t>(M) * tw * 16u;
    const size_t total_bytes = static_cast<size_t>(
        (static_cast<uint64_t>(M) * tw + other_region_words +
         static_cast<uint64_t>(M) * tw) * 16u);
    hbm_bytes.assign(total_bytes, 0);

    std::vector<uint16_t> lanes;
    for (uint32_t j = 0; j < M; ++j) {
        const uint32_t gt = spec_.base_tile + static_cast<uint32_t>(smc_id) * M + j;
        if (gt >= spec_.total_tiles) continue;   // 空槽跳过: 不碰共享 other 区

        tile_input_lanes(gt, seed, lanes);
        const size_t in_off = static_cast<size_t>(j) * tw * 16u;
        for (size_t i = 0; i < lanes.size(); ++i) {
            app::write_u16_le(hbm_bytes, in_off + i * 2u, lanes[i]);
        }

        other_segment_lanes(gt, seed, lanes);
        const size_t oth_off = static_cast<size_t>(oth_base_b) +
            static_cast<size_t>(j % spec_.other_cycle) * spec_.other_words * 16u;
        for (size_t i = 0; i < lanes.size(); ++i) {
            app::write_u16_le(hbm_bytes, oth_off + i * 2u, lanes[i]);
        }
    }
}

// ==========================================
// 固定地址模式: resident 基址 / 分段 HBM 镜像
// ==========================================
// getter 预烘 base_tile 偏移: 基类 assemble 用 j-local 偏移(j*tile_bytes)
// 叠加, 得到全局地址 in_base + gt*tile_bytes(gt = base_tile + j)。
// other 段: FLAT_ROW 的 base_tile 已按 tiles_per_row 对齐(from_env 校验),
// gt%tiles_per_row == j%tiles_per_row, 段址从 oth_base 起即可; 其余模式
// 段号 = gt, 预烘 base_tile*段长。
uint64_t MulLsuOp::resident_in_base(uint32_t M, uint16_t in_words) const {
    if (!spec_.use_fixed_addr) return LsuOpBase::resident_in_base(M, in_words);
    return spec_.in_base + static_cast<uint64_t>(spec_.base_tile) * in_words * 16u;
}
uint64_t MulLsuOp::resident_oth_base(uint32_t M, uint16_t in_words) const {
    if (!spec_.use_fixed_addr) return LsuOpBase::resident_oth_base(M, in_words);
    const uint64_t seg_off = (spec_.mode == MulCaseSpec::FLAT_ROW)
        ? 0 : static_cast<uint64_t>(spec_.base_tile) * spec_.other_words * 16u;
    return spec_.oth_base + seg_off;
}
uint64_t MulLsuOp::resident_out_base(uint32_t M, uint16_t in_words,
                                     uint32_t other_region_words) const {
    if (!spec_.use_fixed_addr)
        return LsuOpBase::resident_out_base(M, in_words, other_region_words);
    return spec_.out_base + static_cast<uint64_t>(spec_.base_tile) * in_words * 16u;
}

// 固定地址 8-SMC 切片模式: intlv = 每 SMC 分到的连续切片跨度。
// SMC k、指令 j 的物理地址 = (槽基址 + (base_tile+j)*区段长) + k*intlv
//                          = 槽基址 + (base_tile + k*M + j)*区段长 = 全局 gt 位置
// (与 golden 的槽位序 gt=base+smc*M+j 完全一致, 张量在前述槽内逐 gt 紧排)。
uint64_t MulLsuOp::resident_in_intlv(uint32_t M, uint16_t in_words) const {
    if (!slice_mode()) return LsuOpBase::resident_in_intlv(M, in_words);
    return static_cast<uint64_t>(M) * in_words * 16u;
}
uint64_t MulLsuOp::resident_oth_intlv(uint32_t M, uint16_t oth_words) const {
    if (!slice_mode()) return LsuOpBase::resident_oth_intlv(M, oth_words);
    // FLAT_ROW: other 段是"每行一份"的共享行块(case4 in1 只存一份)——
    // 8 个 SMC 读同一地址, intlv=0 即全体广播(phys = gr_base)。
    if (spec_.mode == MulCaseSpec::FLAT_ROW) return 0;
    return static_cast<uint64_t>(M) * oth_words * 16u;
}
uint64_t MulLsuOp::resident_out_intlv(uint32_t M, uint16_t out_words) const {
    if (!slice_mode()) return LsuOpBase::resident_out_intlv(M, out_words);
    return static_cast<uint64_t>(M) * out_words * 16u;
}

namespace {
void write_hex16(const std::string& path, const uint8_t* data, size_t bytes) {
    std::ofstream ofs(path);
    if (!ofs) return;
    for (size_t off = 0; off + 16 <= bytes; off += 16) {
        for (int b = 15; b >= 0; --b) {
            ofs << std::hex << std::setfill('0') << std::setw(2)
                << static_cast<unsigned>(data[off + b]);
        }
        ofs << "\n";
    }
}
std::string hex64(uint64_t v) {
    std::ostringstream ss;
    ss << "0x" << std::hex << std::setfill('0') << std::setw(8) << v;
    return ss.str();
}
} // namespace

// 固定地址模式: 镜像按段写(全局 input/other 段 + out 段地址, output 不预置),
// 段基址记进 mul_addr_map.json, host 侧 runner 按绝对地址加载/回读。
// 逐 SMC 累积切片: assemble 对每个 SMC 调一次本函数, 每次拿到该 SMC 窗口
// buffer([input(M tile) | other(区) | output(留0)])的 input/other 前半段,
// 按切片序拼成全局张量(每 SMC 的切片 = 全局 gt 空间里连续的一段, 见
// resident_*_intlv), 末个 SMC 时落盘。单 SMC0 模式下 num_smc=1, 行为等同
// "直接写一整段"。
bool MulLsuOp::write_hbm_image(uint8_t smc, const std::vector<uint8_t>& hbm_data,
                               const std::string& hbm_init_dir) const {
    if (!spec_.use_fixed_addr)
        return LsuOpBase::write_hbm_image(smc, hbm_data, hbm_init_dir);

    const uint32_t M = spec_.tiles_per_sim;
    const uint32_t tw = spec_.tile_words;
    const size_t in_slice  = static_cast<size_t>(M) * tw * 16u;
    const size_t oth_slice = (spec_.mode == MulCaseSpec::FLAT_ROW)
        ? static_cast<size_t>(spec_.tiles_per_row) * spec_.other_words * 16u  // 广播: 单份行块
        : static_cast<size_t>(M) * spec_.other_words * 16u;                  // 切片
    if (hbm_data.size() <
        in_slice + static_cast<size_t>(spec_.other_region_words()) * 16u) {
        std::cerr << "ERROR: hbm buffer 小于分段总长\n";
        return false;
    }

    const uint32_t n_smc = desc_.num_smc;   // 8(切片) 或 1(单 SMC0)
    const bool bcast_oth = (spec_.mode == MulCaseSpec::FLAT_ROW);

    if (smc == 0) {
        fx_in_acc_.assign(in_slice * n_smc, 0);
        fx_oth_acc_.assign(oth_slice * (bcast_oth ? 1u : n_smc), 0);
    }
    std::copy(hbm_data.begin(), hbm_data.begin() + in_slice,
              fx_in_acc_.begin() + static_cast<size_t>(smc) * in_slice);
    if (!bcast_oth || smc == 0) {
        const size_t oth_pos = bcast_oth ? 0u : static_cast<size_t>(smc) * oth_slice;
        std::copy(hbm_data.begin() + in_slice, hbm_data.begin() + in_slice + oth_slice,
                  fx_oth_acc_.begin() + oth_pos);
    }
    if (static_cast<uint32_t>(smc) + 1u != n_smc) return true;   // 仍在累积

    // ---- 末个 SMC: 落盘全局镜像 ----
    const std::string f_in  = "memory_init_in.hex";
    const std::string f_oth = "memory_init_oth.hex";
    write_hex16(hbm_init_dir + "/" + f_in,  fx_in_acc_.data(),  fx_in_acc_.size());
    write_hex16(hbm_init_dir + "/" + f_oth, fx_oth_acc_.data(), fx_oth_acc_.size());

    const uint64_t in_addr  = resident_in_base(M, tw);
    const uint64_t oth_addr = resident_oth_base(M, tw);
    const uint64_t out_addr = resident_out_base(M, tw, 0);
    std::ofstream f(hbm_init_dir + "/mul_addr_map.json");
    if (!f) {
        std::cerr << "ERROR: 无法写 mul_addr_map.json\n";
        return false;
    }
    f << "{\n";
    f << "  \"mode\": \"" << (spec_.fixed_smc8 ? "fixed_addr_slice8" : "fixed_addr_smc0") << "\",\n";
    f << "  \"gr_formula\": \"phys = gr_base + smc_id*intlv\",\n";
    f << "  \"num_smc\": " << n_smc << ",\n";
    f << "  \"case_id\": " << static_cast<uint32_t>(spec_.case_id) << ",\n";
    f << "  \"base_tile\": " << spec_.base_tile << ",\n";
    f << "  \"tiles\": " << M << ",\n";
    f << "  \"tile_bytes\": " << (tw * 16u) << ",\n";
    f << "  \"intlv\": {\"input\": \"" << hex64(resident_in_intlv(M, tw))
      << "\", \"other\": \"" << hex64(resident_oth_intlv(M, spec_.other_words))
      << "\", \"output\": \"" << hex64(resident_out_intlv(M, tw)) << "\"},\n";
    f << "  \"segments\": [\n";
    f << "    {\"name\": \"input\", \"file\": \"" << f_in
      << "\", \"addr\": \"" << hex64(in_addr)
      << "\", \"bytes\": " << fx_in_acc_.size() << "},\n";
    f << "    {\"name\": \"other\", \"file\": \"" << f_oth
      << "\", \"addr\": \"" << hex64(oth_addr)
      << "\", \"bytes\": " << fx_oth_acc_.size() << "}\n";
    f << "  ],\n";
    f << "  \"out\": {\"addr\": \"" << hex64(out_addr)
      << "\", \"bytes\": " << (in_slice * n_smc) << "}\n";
    f << "}\n";

    // ---- TB 兼容镜像: 每个 1MB 全局窗口一份 memory_init<w+1>.hex ----
    // RTL TB 不读段表; 它的 bmc_ds2..ds9 各覆盖一张 1MB 全局窗口(bm0 交叉开关
    // 按绝对地址路由, case2 实测: smc1 写 0x81100 落进 ds2@0x81100 —— 地址窗
    // 而非端口隔离)。窗口 w 内容 -> memory_init<w+1>.hex, 格式同 TB:
    //   "@<16B 字地址>(小写)" 稀疏跳转 + 32 hex/行(行内 MSB 在前)。
    // out 区不落盘(运行时由 DUT 写)。>=8MB 的地址 TB 无窗口可放, 告警跳过。
    // 纯 FPGA 出包(不做 RTL 仿真)时设 MUL_TB_MIRROR=0 整块跳过: demo 图的
    // oth/out 段在 256MB 槽位(超出 TB 窗口), 大 case 的 input 段跨 1MB 窗口
    // 边界, 这些布局本来就不可能进 TB; 跳过可避免镜像校验误阻断 host 段文件
    // 的生成(host 段文件 + mul_addr_map.json 上方已落盘, 不受影响)。
    const char* tb_mirror_env = std::getenv("MUL_TB_MIRROR");
    if (!(tb_mirror_env && std::string(tb_mirror_env) == "0")) {
        struct seg_t {
            uint64_t    addr;
            const std::vector<uint8_t>* data;
            const char* name;
        };
        const seg_t segs[2] = {
            {in_addr,  &fx_in_acc_,  "input"},
            {oth_addr, &fx_oth_acc_, "other"},
        };
        constexpr uint64_t kWin = 1u << 20;   // 1MB / ds
        constexpr uint32_t kNumWin = 8;       // bmc_ds2..ds9
        for (uint32_t w = 0; w < kNumWin; ++w) {
            const uint64_t w_lo = static_cast<uint64_t>(w) * kWin;
            const uint64_t w_hi = w_lo + kWin;
            std::ofstream tf(hbm_init_dir + "/memory_init" +
                             std::to_string(w + 1) + ".hex");
            if (!tf) {
                std::cerr << "ERROR: 无法写 memory_init" << (w + 1) << ".hex\n";
                return false;
            }
            tf << "@0\n";
            for (const seg_t& s : segs) {
                const uint64_t s_lo = s.addr;
                const uint64_t s_hi = s.addr + s.data->size();
                if (s_hi <= w_lo || s_lo >= w_hi) continue;
                if (s_lo < w_lo || s_hi > w_hi) {
                    std::cerr << "ERROR: 固定地址段 " << s.name
                              << " 跨 1MB 窗口边界, TB 镜像不支持\n";
                    return false;
                }
                if ((s_lo & 0xF) || (s.data->size() & 0xF)) {
                    std::cerr << "ERROR: 固定地址段 " << s.name
                              << " 未 16B 对齐, TB 镜像不支持\n";
                    return false;
                }
                tf << "@" << std::hex << ((s_lo - w_lo) >> 4) << std::dec << "\n";
                for (size_t i = 0; i < s.data->size(); i += 16) {
                    for (int b = 15; b >= 0; --b) {
                        static const char* kHex = "0123456789abcdef";
                        const uint8_t v = (*s.data)[i + b];
                        tf << kHex[v >> 4] << kHex[v & 0xF];
                    }
                    tf << "\n";
                }
            }
        }
    }
    return true;
}

// ==========================================
// MUL_CASE 流程: 期望值 / meta / post 钩子工件
// ==========================================
bool MulLsuOp::write_case_artifacts(const std::string& case_root, uint32_t seed,
                                    uint32_t sim_index) const {
    const uint32_t M = spec_.tiles_per_sim;
    const uint32_t slots = static_cast<uint32_t>(desc_.num_smc) * M;
    const uint32_t tw = spec_.tile_words;
    const uint32_t tile_bytes = tw * 16u;
    const uint32_t other_region_words = spec_.other_region_words();   // 256W 对齐
    // 固定地址模式: 回读缓冲 = out 段本身(runner 按绝对地址取), 段内偏移 0
    const uint32_t out_base_w = spec_.use_fixed_addr
        ? 0 : (M * tw + other_region_words);   // 输出区 word 偏移

    // ---- expected_tiles.bin: 槽位序 = smc*M + j ----
    {
        std::vector<uint8_t> all(static_cast<size_t>(slots) * tile_bytes, 0);
        std::vector<uint8_t> tile;
        for (uint32_t smc = 0; smc < desc_.num_smc; ++smc) {
            for (uint32_t j = 0; j < M; ++j) {
                const uint32_t gt = spec_.base_tile + smc * M + j;
                tile_expected_bytes(gt, seed, tile);
                std::copy(tile.begin(), tile.end(),
                          all.begin() + static_cast<size_t>(smc * M + j) * tile_bytes);
            }
        }
        std::ofstream f(case_root + "/expected_tiles.bin", std::ios::binary);
        if (!f) {
            std::cerr << "ERROR: 无法写 " << case_root << "/expected_tiles.bin\n";
            return false;
        }
        f.write(reinterpret_cast<const char*>(all.data()),
                static_cast<std::streamsize>(all.size()));
    }

    // ---- mul_case_meta.json (verify_mul_tiles.py 用) ----
    {
        const char* mode_str = "flat_tile";
        switch (spec_.mode) {
            case MulCaseSpec::SCALAR:   mode_str = "scalar";   break;
            case MulCaseSpec::BCAST:    mode_str = "bcast";    break;
            case MulCaseSpec::FLAT_ROW: mode_str = "flat_row"; break;
            default: break;
        }
        std::ofstream f(case_root + "/mul_case_meta.json");
        if (!f) {
            std::cerr << "ERROR: 无法写 " << case_root << "/mul_case_meta.json\n";
            return false;
        }
        f << "{\n";
        f << "  \"case_id\": " << static_cast<uint32_t>(spec_.case_id) << ",\n";
        f << "  \"dtype\": \""
          << (spec_.dtype == op::MulDataType::FP16 ? "fp16" : "fp32") << "\",\n";
        f << "  \"mode\": \"" << mode_str << "\",\n";
        f << "  \"total_elems\": " << spec_.total_elems << ",\n";
        f << "  \"row_elems\": " << spec_.row_elems << ",\n";
        f << "  \"tile_words\": " << tw << ",\n";
        f << "  \"other_words\": " << spec_.other_words << ",\n";
        f << "  \"bcast_period\": " << spec_.bcast_period << ",\n";
        f << "  \"tiles_per_row\": " << spec_.tiles_per_row << ",\n";
        f << "  \"other_cycle\": " << spec_.other_cycle << ",\n";
        f << "  \"other_region_words\": " << other_region_words << ",\n";
        f << "  \"tiles_per_sim\": " << M << ",\n";
        f << "  \"base_tile\": " << spec_.base_tile << ",\n";
        f << "  \"num_smc\": " << static_cast<uint32_t>(desc_.num_smc) << ",\n";
        f << "  \"total_tiles\": " << spec_.total_tiles << ",\n";
        f << "  \"real_words\": " << spec_.real_words << ",\n";
        f << "  \"elems_per_word\": " << spec_.elems_per_word() << ",\n";
        f << "  \"out_base_w\": " << out_base_w << ",\n";
        if (spec_.use_fixed_addr) {
            // 推理 demo 内存规划(host 全局地址, SMC0 切片起点)
            f << "  \"fixed_addr\": true,\n";
            f << "  \"fixed_smc8\": " << (spec_.fixed_smc8 ? "true" : "false") << ",\n";
            f << "  \"in_base\": \""  << hex64(resident_in_base(M, tw)) << "\",\n";
            f << "  \"oth_base\": \"" << hex64(resident_oth_base(M, tw)) << "\",\n";
            f << "  \"out_base\": \"" << hex64(resident_out_base(M, tw, 0)) << "\",\n";
        }
        f << "  \"seed\": " << seed << ",\n";
        f << "  \"sim_index\": " << sim_index << "\n";
        f << "}\n";
    }

    // ---- llama_verify.env (smsim post 钩子, LLAMA_VERIFY_TYPE=mulcase 分流) ----
    {
        std::ofstream f(case_root + "/llama_verify.env");
        if (!f) {
            std::cerr << "ERROR: 无法写 " << case_root << "/llama_verify.env\n";
            return false;
        }
        f << "LLAMA_VERIFY_TYPE=mulcase\n";
        f << "LLAMA_SITE=case" << static_cast<uint32_t>(spec_.case_id) << "\n";
        f << "LLAMA_BASE=" << spec_.base_tile << "\n";
        f << "LLAMA_NUM_SMC=" << static_cast<uint32_t>(desc_.num_smc) << "\n";
        f << "MUL_META=" << case_root << "/mul_case_meta.json\n";
        f << "MUL_EXPECTED=" << case_root << "/expected_tiles.bin\n";
    }

    // ---- 分片覆盖提示 ----
    const uint32_t covered = spec_.base_tile +
        static_cast<uint32_t>(desc_.num_smc) * M;
    if (covered < spec_.total_tiles) {
        std::cout << "[mul_case] 本片覆盖全局 tile [" << spec_.base_tile << ", "
                  << covered << ") / " << spec_.total_tiles
                  << "; 续跑下一片请设 MUL_BASE_TILE=" << covered
                  << " 重新生成\n";
    } else {
        std::cout << "[mul_case] 本片覆盖到 tile " << spec_.total_tiles
                  << " (全部剩余 tiles)\n";
    }
    return true;
}

} // namespace lsu
} // namespace aiacc
