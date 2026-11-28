#ifndef MM_LSU_OP_H
#define MM_LSU_OP_H

#include "../lsu_op_base.h"
#include "../../op/mm/mm_op.h"

namespace aiacc {
namespace lsu {

// mm 动态 K：LDB 按 K 块换入 A/B，同一 K_chunk compute body 外循环 num_k_blocks 次。
// M=8：K_chunk=32；M=1（MM_M=1）：K_chunk=256（见 MM_M1_PLAN.md）。
// MM_K_BATCH>1 时一次 LDB 灌多块到 bank 连续地址，再连续多段 compute（换 a_addr/b_addr）。
class MmLsuOp : public LsuOpBase {
public:
    MmLsuOp() = default;
    ~MmLsuOp() override = default;

    std::string get_name() const override { return "mm"; }

    std::vector<op::IqInstructionFile> generate_compute_iq_files() const override;

    // 指定 UR 读基址与 k_block（batch 内第 i 块：a_addr=i*a_words，b_addr=i*b_words；
    // fp16 下二者不同，不可共用 a 步长）。
    // zp_addr/scale_addr：本 batch 内 group 槽位基址（通常 = local_group * kZpWordsPerSmc）。
    std::vector<op::IqInstructionFile> generate_compute_iq_files_for_k_block(
        uint8_t a_addr, uint8_t b_addr, uint32_t k_block,
        uint8_t zp_addr = 0, uint8_t scale_addr = 0) const;

    void generate_golden_for_smc(
        uint8_t smc_id,
        const std::map<std::string, std::vector<uint8_t>>& input_datas,
        std::vector<uint8_t>& golden_out) const override;

    void generate_hbm_data(uint8_t smc_id, uint32_t seed,
                           std::vector<uint8_t>& hbm_bytes) const;

    bool assemble_full_case() const;

    // 多 stage 落地版式（真 LDB load / compute / 真 STB store 三阶段）：
    //   smi_iq_inst/stage_0 = load(LDB/LDBAXI)、stage_1 = compute、stage_2 = store(STB/STBAXI)。
    // 由 tb_aiacc_top_v04_f_multi_stage.v 逐阶段等 smi_iq_done 顺序执行。
    // 通过环境变量 MM_MULTISTAGE=1 时，assemble_full_case 会委托到这里。
    bool assemble_multistage_case() const;

    static LsuComputeDesc default_compute_desc();

private:
    // zp/scale：32 列按 2-word 间插到 8 SMC → 每 SMC 拥有 4 列 = 4 words（每 word 复制满字）。
    static constexpr uint32_t kZpWordsPerSmc = 4u;
    static constexpr uint32_t kScaleWordsPerSmc = 4u;

    /** 1 = decode GEMV；8 = 现网 GEMM。读环境变量 MM_M。 */
    uint32_t m_rows() const;
    bool is_m1() const { return m_rows() == 1u; }
    /** MM_QUANT=fp16 → 稠密 fp16×fp16（无 zp/scale）；默认 GPTQ INT4。 */
    bool is_fp16() const;
    /** M=1 → 256；M=8 → 32。 */
    uint32_t k_chunk() const;
    /** M=1 replicate：每 SMC 32 word；M=8：4 word。 */
    uint32_t a_words_per_smc() const;
    /** GPTQ M=8：4；GPTQ M=1：32；fp16 M=8：16（INT4 的 4×）。 */
    uint32_t b_words_per_smc() const;
    /** M=1：1 word；M=8：8 word。 */
    uint32_t out_words() const;

    uint32_t k_total() const;
    uint32_t num_k_blocks() const;
    uint64_t k_block_stride_bytes() const;
    // 量化 group 大小（外部张量或默认 64）。
    uint32_t quant_group_size() const;
    // 一次 LDB 灌入的 K 块数；环境变量 MM_K_BATCH，默认 4（M=1 默认 1）。
    // zp/scale 按 group 多槽写入 bank4/5（槽距 kZpWordsPerSmc），可跨 group。
    uint32_t k_batch_size() const;

    // HBM 密铺：端口按 word_count*16 连续排布（不再每端口垫 4KB）。
    // 每 K 块 Load 仍写到同一套 UR bank 地址（覆盖写）；HBM 源地址按块步进。
    uint64_t seg_stride_bytes(uint16_t word_count) const override;

    // store 落点须在【所有】K 块输入之后：基类只按一个块算(=k_block_stride)，
    // K>chunk 时会压到 kb1+ 的输入区，导致 verify 读到旧输入而非结果。此处 ×num_k_blocks。
    uint64_t store_gr_base() const override;

    std::vector<op::IqInstructionFile> generate_load_iq_files_for_k_block(uint32_t k_block) const;

    // 将 kb_begin .. kb_begin+batch_n-1 的 A/B 写入 bank 连续地址；
    // zp/scale 按本 batch 内相对 group 槽写入 bank4/5（槽 s → word s*4）。
    std::vector<op::IqInstructionFile> generate_load_iq_files_for_k_batch(
        uint32_t kb_begin, uint32_t batch_n) const;

    void append_load_port_iq(std::vector<op::IqInstructionFile>& all,
                             uint8_t bank,
                             uint16_t ur_word_offset,
                             uint16_t word_count,
                             uint64_t gr_base,
                             uint8_t inst_id) const;

    uint16_t compute_body_cycles() const;
    uint16_t load_block_cycles() const;
    uint16_t compute_after_load_gap() const;

    void build_test_tensors(uint8_t smc_id, uint32_t seed,
                            std::vector<float>& a,
                            std::vector<uint8_t>& bq_u4,
                            std::vector<uint8_t>& zp_bank0,
                            std::vector<uint8_t>& scale_bank0) const;
    void build_test_tensors(uint8_t smc_id, uint32_t seed,
                            std::vector<float>& a,
                            std::vector<uint8_t>& bq_u4,
                            std::vector<float>& b_fp32,
                            std::vector<uint8_t>& zp_bank0,
                            std::vector<uint8_t>& scale_bank0) const;

    // 从算子请求或外部张量目录取 per-列 zp/scale（N=64）。
    // k_block>0 且为外部 GPTQ 数据时，选取 scale_group=(k_block*k_chunk)/group_size 那一组。
    void extract_zp_scale_cols(std::vector<uint8_t>& zp_col,
                               std::vector<float>& scale_col,
                               uint32_t k_block = 0) const;

    struct ExternalTensors {
        bool attempted = false;
        bool valid = false;
        std::vector<float> a;
        std::vector<uint8_t> bq;
        std::vector<float> b_fp32;  // fp16 模式稠密 B（K×64）
        std::vector<uint8_t> zp;    // [num_groups, 64] row-major u4
        std::vector<float> scale;   // [num_groups, 64] row-major fp32
        uint32_t group_size = 64u;
        uint32_t num_groups = 1u;
    };
    void ensure_external_loaded() const;
    mutable ExternalTensors ext_;
};

}  // namespace lsu
}  // namespace aiacc

#endif  // MM_LSU_OP_H
