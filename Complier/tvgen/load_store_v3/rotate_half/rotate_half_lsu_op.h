#ifndef ROTATE_HALF_LSU_OP_H
#define ROTATE_HALF_LSU_OP_H

#include <cstdlib>

#include "../lsu_op_base.h"
#include "../../op/rotate_half/rotate_half_op.h"

namespace aiacc {
namespace lsu {

// rotate_half (RoPE, FP16)：对每 row（128 fp16 = 16 word）
//   Y = cat(-X2, X1)，X1=X[0:64]（低 8 word），X2=X[64:128]（高 8 word）
//
// 支持形状（同一 row 流，仅 row 数不同）：
//   Prefill 1x256x32x128 = 8192 rows；Decode 1x1x32x128 = 32 rows。
//   一个 tile = 16 rows = 256 word（满 bank）。
//
// 实现划分：
//   - 半区交换：load 段自定义 LDB 分段寻址（DDR 高半 -> UR 低半，低半 -> 高半），
//     每 row 两条 8-word LDB/LDBAXI（tile 内 32 条）。load 阶段时序独立，bubble 不影响正确性。
//   - 符号翻转：compute 段 UR 线性读出，与 bank1 掩码表做 LOGIC XOR
//     （掩码 word s：s%16<8 -> 每 lane 0x8000；s%16>=8 -> 0x0000）。
//   - store：线性 bulk STB（DDR 输出即自然布局的 rotate_half(X)）。
class RotateHalfLsuOp : public LsuOpBase {
public:
    RotateHalfLsuOp() = default;
    ~RotateHalfLsuOp() override = default;

    std::string get_name() const override { return "rotate_half"; }

    std::vector<op::IqInstructionFile> generate_compute_iq_files() const override;

    // input 端口自定义半区交换 load；mask 端口走标准 bulk load
    std::vector<op::IqInstructionFile> generate_load_iq_files() const override;

    // store：STB ur_rd_line_cnt 同为 8bit 精确行数（0 会挂死），256 字必须拆 <=128 段
    std::vector<op::IqInstructionFile> generate_store_iq_files() const override;

    void generate_golden_for_smc(
        uint8_t smc_id,
        const std::map<std::string, std::vector<uint8_t>>& input_datas,
        std::vector<uint8_t>& golden_out) const override;

    // mask 端口是常量表、input 是 fp16，必须覆写（基类默认 fp32 随机）
    void generate_hbm_data(uint8_t smc_id, uint32_t seed,
                           std::vector<uint8_t>& hbm_bytes) const override;

    // 多 tile 组装（自定义，参考基类 resident 布局；TB 资源受限的分批版式）：
    //   TB 限制：MAX_MULTI_STAGES=512（=> 3M<=512）且 HBM 模型 65536 行，
    //   故每批 M<=170。窗口布局（output 原地写回 input 区，省一半 HBM）：
    //     DDR = [input 区 M*words 紧排（兼 output）| mask 区 words（共享，在末尾）]
    //   tile j（全局 tile = base_tile + j，随机种子按全局下标，跨批可复现）→
    //   stage 3j=Load(input tile j 半区交换 + mask 重载) / 3j+1=Compute / 3j+2=Store(原地)。
    // 产物差异 vs 单 tile：
    //   - output_bank/bank2_final.hex = 最后一个 tile 的 golden（供 UR compare）；
    //   - output_bank/golden_ddr.hex      = M*words 行（供 verify_ddr_v3 multitile 比对）；
    //   - meta_v3.json 增加 "multitile": {"tiles": M, "tile_words": words}。
    bool assemble_full_case_multitile_rh(uint32_t M, uint32_t base_tile = 0) const;

    static LsuComputeDesc default_compute_desc(uint16_t words = WORDS_PER_TILE);

    static constexpr uint16_t ROW_WORDS      = op::RH_ROW_WORDS;   // 16
    static constexpr uint16_t HALF_WORDS     = op::RH_HALF_WORDS;  // 8
    static constexpr uint16_t ROWS_PER_TILE  = 16;
    static constexpr uint16_t WORDS_PER_TILE = ROWS_PER_TILE * ROW_WORDS;  // 256
    static constexpr uint16_t MASK_WORDS     = WORDS_PER_TILE;             // 展开掩码 256 word

    // ------------------------------------------------------------------
    // 团队 GR 地址槽位约定（FPGA / 系统联调专用，RH_ADDR_SLOTS=1 生效）：
    //   in0=0x0000_0000, in1=0x1000_0000, ..., in6=0x6000_0000
    //   out0=0x7000_0000, out1=0x8000_0000   （每槽 256MB，输入/输出隔离）
    // 本算子映射：in0 = X tensor，in1 = mask 常量表，out0 = Y tensor。
    //
    // RTL（ldb/stb axi conv）官方语义：物理地址 = gr_base + smc_id*gr_intlv，
    // 每 SMC 拥有 [base+id*intlv, base+(id+1)*intlv)。默认 intlv=0x1000_0000 表示
    // "每 SMC 私有 256MB 窗口+窗口内紧凑偏移"；与槽位 base 混用时 smc_k 的窗口会
    // 跨槽互撞（如 smc7 的 in0 落在 out0 槽），故 slots 模式必须改用
    // intlv = 槽宽/8 = 32MB：8 个 SMC 在槽内各占一片 [slot_base + k*32MB, +32MB)。
    //
    // 注意：仿真 TB 的 HBM 模型仅截 23bit（ae350_ram_subsystem RAMBRG_ADDR_WIDTH），
    // 256MB/1.75GB 地址在仿真里回卷互撞，slots 布局无法被 RTL TB 验证，仅供 FPGA
    // 打包（runner 侧 --hbm-stride 需同步 32MB，runner 已从 meta 自动读取）。
    static constexpr uint64_t SLOT_IN0_BASE    = 0x00000000ULL;  // X
    static constexpr uint64_t SLOT_IN1_BASE    = 0x10000000ULL;  // mask
    static constexpr uint64_t SLOT_OUT0_BASE   = 0x70000000ULL;  // Y
    static constexpr uint64_t SLOT_BYTES       = 0x10000000ULL;  // 256MB/槽
    static constexpr uint64_t SLOT_SMC_SLICES  = 8;
    static constexpr uint64_t SLOT_SMC_STRIDE  = SLOT_BYTES / SLOT_SMC_SLICES;  // 32MB

    static bool addr_slots_mode() {
        const char* e = std::getenv("RH_ADDR_SLOTS");
        return e != nullptr && std::atoi(e) != 0;
    }

    // ------------------------------------------------------------------
    // 真实 llama2 数据模式（RoPE 追踪流）：env RH_X1_BIN + RH_X2_BIN 同时设置生效。
    // X = 逐 128 维行拼接 [X1 | X2]（HF llama q/k 自然布局；离线已位级验证
    // rotate_half(X) 的两半 == 真实的 -X2 / X1 流，数据源如
    // op/mul/llama2_7b_layer0/03_rotary_0073 与 04_rotary_0074 的 self.bin）。
    // bin 布局：token 主序，每 token = 32 行 × 64 维 fp16（d 最快）= 2048 fp16
    // = 4096B = "半维 tile"；一个完整 token 恰 = 2 个本算子 tile。
    // token 划分与 load_store_v3/rotary 完全对齐：smsc k 处理 token 区间
    // [RH_TOK_BASE + k*RH_TOK_PER_SMC, +RH_TOK_PER_SMC)（默认 64，SPAN=512/part）；
    // 每批 tile/SMC = 2*TOK_PER_SMC = 128（384 stage、(128+1)*256 行，TB 允许）。
    static bool real_data_mode() {
        return std::getenv("RH_X1_BIN") != nullptr &&
               std::getenv("RH_X2_BIN") != nullptr;
    }
    static uint32_t real_tok_base() {
        const char* e = std::getenv("RH_TOK_BASE");
        return e ? static_cast<uint32_t>(std::strtoul(e, nullptr, 0)) : 0u;
    }
    static uint32_t real_tok_per_smc() {
        const char* e = std::getenv("RH_TOK_PER_SMC");
        return e ? static_cast<uint32_t>(std::strtoul(e, nullptr, 0)) : 64u;
    }

    // 掩码表内容（load 后 UR 中的布局）：word s 低半（s%16<8）翻符号，高半不变
    static bool mask_negates(uint16_t word_idx) {
        return (word_idx % ROW_WORDS) < HALF_WORDS;
    }
};

} // namespace lsu
} // namespace aiacc

#endif // ROTATE_HALF_LSU_OP_H
