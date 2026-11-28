#ifndef MATMUL_F16_LSU_OP_H
#define MATMUL_F16_LSU_OP_H

#include <array>
#include <cstdint>
#include <map>

#include "../lsu_op_base.h"
#include "../../op/matmul_f16/matmul_f16_op.h"

namespace aiacc {
namespace lsu {

// mm 动态 K：LDB 按 K 块换入 A/B，同一 K_chunk compute body 外循环 num_k_blocks 次。
// M=8：K_chunk=32；M=1（MM_M=1）：K_chunk=256（见 MM_M1_PLAN.md）。
// MM_K_BATCH>1 时一次 LDB 灌多块到 bank 连续地址，再连续多段 compute（换 a_addr/b_addr）。
class MatmulF16LsuOp : public LsuOpBase {
public:
    MatmulF16LsuOp() = default;
    ~MatmulF16LsuOp() override = default;

    std::string get_name() const override { return "MatMul_f16"; }

    std::vector<op::IqInstructionFile> generate_compute_iq_files() const override;

    // 指定 UR 读基址与 k_block（batch 内第 i 块：a_addr=i*a_words，b_addr=i*b_words；
    // fp16 下二者不同，不可共用 a 步长）。
    // zp_addr/scale_addr：本 batch 内 group 槽位基址（通常 = local_group * kZpWordsPerSmc）。
    // out_addr：bank7 累加器 word 基址（含 bank2 暂存同步偏移）；多 tile 时 = tile_j*out_words。
    std::vector<op::IqInstructionFile> generate_compute_iq_files_for_k_block(
        uint8_t a_addr, uint8_t b_addr, uint32_t k_block,
        uint8_t zp_addr = 0, uint8_t scale_addr = 0, uint8_t out_addr = 0) const;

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
    /** MatMul_f16：恒 fp16×fp16（无 zp/scale），不读 MM_QUANT。 */
    bool is_fp16() const;
    /** M=1 → 256；M=8 → 32。 */
    uint32_t k_chunk() const;
    /** M=1 replicate：每 SMC 32 word；M=8：4 word。 */
    uint32_t a_words_per_smc() const;
    /** GPTQ M=8：4；GPTQ M=1：32；fp16 M=8：16；fp16 M=1：128（8 段×16）；
     *  fp16 M=1 + A1：256（8 段×32，恰满 UR bank1）。 */
    uint32_t b_words_per_smc() const;
    /** M=1：2 word（32 列版 1 有效 + 1 补零避免 STBAXI brst=0 单拍挂死；A1 版 2 个全真）
     *  → 1 个 32B round；
     *  M=8：8 word（行 0..7）→ 4 个 32B round（每 round = 行对 2k/2k+1 × 32 列）。 */
    uint32_t out_words() const;

    uint32_t k_total() const;
    uint32_t num_k_blocks() const;

    // ---- N-tile 列窗（LM-head 大 N：每次仿真打包一个 32 列 tile）----
    /** 全局 N 列数：B 文件宽。环境变量 MM_N，默认 64。 */
    uint32_t n_total() const;
    /** 本 case 的 N-tile 序号。环境变量 MM_N_TILE_START，默认 0。 */
    uint32_t n_tile_idx() const;
    /** 本 case 打包的全局列起点 = n_tile_idx × tile_cols()（32 列/tile，A1 64 列/tile）。 */
    uint32_t col_base() const;

    // ---- 多 N-tile 单次仿真装配（受 TB 每通道 1MiB HBM 限制，见 matmul_f16_hbm_store_order）----
    /** 本 case 连续打包的 tile 数：tile n_tile_idx() .. n_tile_idx()+count-1。
     *  环境变量 MM_N_TILE_COUNT，默认 1（= 旧行为，产物逐字节不变）。
     *  多 tile 支持 fp16 M=1 的 channel 与 fixed 两种布局：
     *  · channel：tile j 的 A/B/store 区域经基类 gr_tile_offset_ = j*per_tile 平移；
     *  · fixed：A 跨 tile 共享（in0 一份，不重复铺）；B 逐 tile +j×(nkb×fixed_block_bytes)
     *    = in1 窗内顺序后移 256KB/tile；out0 逐 tile +j×(num_smc×out_words×16) = 256B/tile
     *    （fixed_tile_b_off_/fixed_tile_store_off_，见下）。
     *  bank7 累加器按 out_addr=j*out_words 分槽（各 tile 独立，无需任何复位——
     *  UR 起始全零，tile 间地址不重叠；store 的 STB word_offset 同步偏移）。 */
    uint32_t n_tile_count() const;
    /** 单 tile 每通道字节脚印 = align256(Σ输入区域 stride + store bursts×256)。
     *  M=1 K=4096：align256(1024+32768+256) = 34048 → 1MiB 通道最多 30 tile。 */
    uint64_t per_tile_footprint_bytes() const;

    // fixed 多 tile 的逐 tile 窗内偏移（mutable，仅 assemble/build_hbm_slot_images 内临时
    // 设置，函数末尾恢复为 0；channel 布局恒 0，不计入 tensor_block_base/store_gr_base）。
    // 注意 fixed 分支仍保留 gr_tile_offset_ 项（固定 0），便于旧产物逐字节复现。
    mutable uint64_t fixed_tile_b_off_{0};      // B 窗内偏移 = t × nkb×fixed_block_bytes()
    mutable uint64_t fixed_tile_store_off_{0};  // out0 窗内偏移 = t × num_smc×out_words×16

    // ---- HBM 固定槽位图（demo 内存图）----
    /** MM_SLOT_MAP=fixed：固定槽位（a=0x0, b=0x1000_0000, out0=0x7000_0000；
     *  in2..in6/out1 本算子未用）。slice8：8 个 SMC 共享同一槽窗，按切片 stride 排布
     *  （loads 用 gr_intlv_addr=fixed_slice_bytes()；store 用 out_words×16）。
     *  static：default_compute_desc 也用。 */
    static bool slot_map_fixed();
    /** A1 方案（64 列/tile GEMV，仅 fp16 M=1）：env MM_M1_GEMV_A1=1。tile 32 列→64 列，
     *  每 SMC 8 列 = 2 全真 out word（消灭 16B 补零 pad，HBM 扁平序 = word x 为元素 4x..4x+3）。
     *  B 128→256 word/SMC（恰满 UR bank1，MM_K_BATCH 锁 1）；fixed 切片 2048→4096B。
     *  static：default_compute_desc 也用。 */
    static bool m1_gemv_a1();
    /** slice8 切片 stride（A/B 共用）：≥ max(A,B 单 SMC 块字节数)；A1 的 B = 4096B。 */
    static uint64_t fixed_slice_bytes();
    /** 每 tile 列宽：A1=64，否则 32（M=8 恒 32）。 */
    uint32_t tile_cols() const;
    /** 固定槽位图：每 K 块含 num_smc 个切片 → 块间字节 stride。 */
    uint64_t fixed_block_bytes() const;
    /** 打包第 kb 个 K 块成各 SMC 的 A/B 切片（M=1/M=8、fp16/GPTQ 统一入口，
     *  fp16 M=1 会带列窗）。
     *  n_stride_ovr：B（窗口）的行距列数；0 → n_total()（旧行为）。
     *  col_base_ovr：列窗起点（相对 n_stride 布局）；~0ull → col_base()（旧行为）。
     *  b16_pre：fp16 预转换缓存（与 b_fp32 同布局）；非空则跳过函数内全幅转换——
     *  调用方若有多次 pack（多 kb/多 tile）应预先一次性转换传入，否则本函数每调用
     *  都重新转换整幅 B（热点，128 遍全幅转换实测 ~150s/run）。 */
    void pack_smc_kblock_tensors(const std::vector<float>& a,
                                 const std::vector<uint8_t>& bq_u4,
                                 const std::vector<float>& b_fp32,
                                 uint32_t kb,
                                 std::vector<std::vector<uint8_t>>& smc_a,
                                 std::vector<std::vector<uint8_t>>& smc_b,
                                 size_t n_stride_ovr = 0,
                                 size_t col_base_ovr = ~size_t(0),
                                 const std::vector<uint16_t>* b16_pre = nullptr) const;
    /** 固定槽位图：全 SMC×全 K 块 A/B 切片按绝对地址摊到窗口镜像（ch→line→16B），
     *  供逐窗口写 memory_init<ch+1>.hex。多 tile：A 仅 t==0 铺一次（跨 tile 共享），
     *  B 逐 tile 经 fixed_tile_b_off_ 窗内后移。 */
    void build_hbm_slot_images(
        std::map<uint32_t, std::map<uint64_t, std::array<uint8_t, 16>>>& win) const;

    // ---- HBM tensor-major 布局（每输入张量一个连续区域，区域内按 K 块密铺）----
    // 区域 stride = align256(num_k_blocks × word_count × 16)；区域基址 256B 对齐。
    // AXI 合法性：burst ≤ 256B，区域基址 256B 对齐 + 块内步长整除 4096 → 任何 burst 不跨 4KB 页。
    uint64_t region_stride_bytes(uint16_t word_count) const;
    // 张量区域基址 = 前序各区域 stride 累加（端口顺序同 desc_.inputs 字典序 a<b）。
    uint64_t tensor_region_base(const std::string& name) const;
    // 第 kb 个 K 块的字节地址 = 区域基址 + kb × word_count×16。
    uint64_t tensor_block_base(const std::string& name, uint32_t kb) const;
    // 量化 group 大小（外部张量或默认 64）。
    uint32_t quant_group_size() const;
    // 一次 LDB 灌入的 K 块数；环境变量 MM_K_BATCH，默认 4（M=1 默认 1）。
    // zp/scale 按 group 多槽写入 bank4/5（槽距 kZpWordsPerSmc），可跨 group。
    uint32_t k_batch_size() const;

    // store 落点 = 所有输入区域之后（各区域 256B 对齐，末端天然对齐）。
    // UR 侧：每块 Load 覆盖写到相同 bank 基址；HBM 侧：各块在各自张量区域内有独立偏移。
    uint64_t store_gr_base() const override;

    // 写回发码（照 MatMul_NT_w4f16 的 D5 口径）：非 fixed 槽位图时不走基类的一条
    // STB + 单条长 burst STBAXI，而是把 bank7 的 word_count 个 f32 word 拆成
    // word_count/2 个 256B 块逐 round 发 STBAXI：第 k 块 2 拍(32B) 落在
    // gr_base + k*256，SMC s 的 32B 在块内偏移 s*32。
    //   · store intlv=0x20 → 8 个 SMC 的 32B 拼成连续 256B 块（FPGA 拼接口径）；
    //   · store intlv=0x10000000（默认）→ 各 SMC 独占通道，扁平顺序由 verify 按地址重建。
    // 每 round 32B（=2 word）是 STBAXI 的最小安全 burst，brst=0 单拍会挂死 AXI。
    // M=1（2 word → 1 round）与基类 append_bulk_store 逐字节等价；M=8 → 4 round。
    // fixed 槽位图回落基类（8 SMC 写同一槽窗内各自切片，与逐 round 32B 不是同一套）。
    std::vector<op::IqInstructionFile> generate_store_iq_files() const override;

    // 参数化版：channel 布局下按显式 (word_offset, gr_base) 发码（多 tile 逐 tile 调用）。
    // word_offset = tile_j*out_words（bank7 槽位偏移），gr_base = tile 内的 store 落点。
    std::vector<op::IqInstructionFile> generate_store_iq_files_for_tile(
        uint16_t word_offset, uint64_t gr_base) const;

    // fixed 槽位图的参数化发码（fixed 多 tile 逐 tile 调用）：与基类
    // LsuOpBase::generate_store_iq_files() 逐字节同构（bulk/非 bulk 两条路径相同），
    // 仅 (word_offset, gr_base) 显式传入。fixed 的 store 是 8 SMC 各写同一槽窗内
    // 32B 切片（store intlv=out_words×16），与逐 round 32B 那套不同，故不复用
    // generate_store_iq_files_for_tile。
    std::vector<op::IqInstructionFile> generate_store_iq_files_fixed_tile(
        uint16_t word_offset, uint64_t gr_base) const;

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

    // D6：launch 首 stage 的 UR 累加域清零（照 MatMul_NT_w4f16 的
    // generate_bank7_clear_iq_files，但清 bank7 + bank6 两个整 256 词）。
    // 背景：FPGA 全链上 UR 内容跨算子残留（llama2 decode 的 reduce_mean 把
    // mean-square 中间结果写 bank7 槽词），本算子引擎读累加种子"恒进位"
    // （out = dot + 槽先验），残留直接污染输出（lmhead 问题算子定案 2026-11-23）。
    // bank6 一并清：op 层 kb0 槽首触的覆写语义以"bank6 恒零"为前提
    // （matmul_f16_op.cpp Phase B 注释），全链下该前提需 launch 级重建。
    // bank_clear_zero_base() 给出 HBM 零区基址（init 镜像显式覆盖、内容确定为 0）。
    // 每 bank 名义 4KB，但 slice8 交错下 LDBAXI 物理地址 = gr_base + smc×4096，
    // 每 bank 实际足迹 = 8 SMC×4KB = 32KB：bank7 零区 @ base，bank6 零区 @ base+0x8000，
    // 共 [base, base+64KB)。fixed 模式零区落 A 窗（ch0）A 数据后 64KB 对齐处
    // （B 窗在 2 tile 仿真时恰满 1MiB 装不下；A 跨 tile 共享、余量不随 tile 数缩）。
    uint64_t bank_clear_zero_base() const;
    std::vector<op::IqInstructionFile> generate_bank_clear_iq_files() const;

    uint16_t compute_body_cycles() const;
    uint16_t load_block_cycles() const;
    uint16_t compute_after_load_gap() const;

    // golden 实现体：b_cols（0 → n_total() 全宽旧行为；多 tile 时为 32×n_tile_count
    // 窗口）、n_stride/col_base_n 为相对窗口的列窗。generate_golden_for_smc 是
    // (0, n_total(), col_base()) 的旧口径委托；多 tile 装配逐 tile 用窗口参数调用。
    void generate_golden_impl_for_smc(uint8_t smc_id, uint32_t b_cols,
                                      size_t n_stride, size_t col_base_n,
                                      std::vector<uint8_t>& golden_out) const;

    // b_cols：fp16 稠密 B 的列数（0 → n_total() 全宽；多 tile 时 = 32×n_tile_count 窗口）。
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
                            std::vector<uint8_t>& scale_bank0,
                            uint32_t b_cols = 0) const;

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

#endif  // MATMUL_F16_LSU_OP_H
