#ifndef MUL_LSU_OP_V2_H
#define MUL_LSU_OP_V2_H

#include "../lsu_op_base.h"
#include "../../op/mul/mul_op.h"

#include <string>
#include <vector>

namespace aiacc {
namespace lsu {

// ==========================================
// MUL_CASE 多形状配置（8 形状预设, FP16, resident 多 tile 流程）
// ==========================================
// 复用 op::MulOp 的三种 ur-r1(other 读口)生成分支:
//   FLAT_TILE (case 1/2/6): 双方同形, flat 逐元素, other 每 tile 一段
//   SCALAR    (case 3/5)  : para_other_scalar_repeat, other=2w
//                           (word0=标量×8 lane 复制, word1=LDBAXI 运输填充)
//   BCAST     (case 7/8)  : para_other_bcast_period, other=行块(16w),
//                           rotary 同款片上块复读
//   FLAT_ROW  (case 4)    : flat 逐元素 + resident 共享 other 区
//                           (other_cycle=tiles_per_row, in1 只存一份)
// 预设以"元素数"描述形状; word/tile 数按 elems_per_word 推导。
struct MulCaseSpec {
    enum Mode : uint8_t { FLAT_TILE = 0, SCALAR = 1, BCAST = 2, FLAT_ROW = 3 };

    uint8_t  case_id{0};          // 0 = 经典 multistage（MUL_CASE 未设）
    op::MulDataType dtype{op::MulDataType::FP16};
    Mode     mode{FLAT_TILE};

    // ---- 形状（元素数） ----
    uint64_t total_elems{0};      // in0/out0 总元素数
    uint64_t row_elems{0};        // 一"行"的元素数(0 = 无行语义)
    uint32_t block_elems{0};      // BCAST: 每 other 块的元素数

    // ---- 推导字段（from_env 填好） ----
    uint16_t tile_words{256};     // 每 tile word 数(=满 bank; >CHUNK=128 时 load/store
                                  // 侧自动拆 2 条子指令, 见 LsuOpBase::BULK_CHUNK_WORDS)
    uint32_t total_tiles{0};      // 全局 tile 数(含补零尾 tile)
    uint64_t real_words{0};       // 有效 word 数(补零前; 仅 case 2 有尾差)
    uint16_t other_words{0};      // other 段 word 数(>=2, 单拍 LDBAXI 禁忌)
    uint16_t bcast_period{0};     // BCAST: 回绕周期(word), 须整除 tile_words
    uint32_t tiles_per_row{0};    // 每 row 的 tile 数(0 = 无行语义)
    uint32_t other_cycle{0};      // resident other 共享周期(FLAT_ROW=tiles_per_row, 其余=M)
    uint32_t tiles_per_sim{0};    // M: 每 SMC 本次仿真的 tile 数
    uint32_t base_tile{0};        // 本次仿真起始全局 tile(分片用)

    // ---- 固定地址模式(推理 demo 用) ----
    // MUL_IN_BASE/MUL_OTH_BASE/MUL_OUT_BASE 任一设置即启用。
    // 语义 = 写进指令的 gr_base(SMC0 切片起点); 硬件物理地址
    //   phys = gr_base + smc_id*gr_intlv_addr   (ldb_ur_axi_conv.v:486-519)
    // intlv 是指令里的自由字段, 两种拓扑:
    //   fixed_smc8=true(默认, 切片并行): num_smc=8, 每区 intlv=切片跨度
    //     (in/out: M*tile_bytes; other: M*段长; FLAT_ROW other: 0=全体广播
    //     同一行块)。8 个 SMC 在同一张全局张量上各扫连续 1/8 切片, 槽位序
    //     gt=base+smc*M+j 与 golden/expected_tiles 不变。
    //   fixed_smc8=false(env MUL_FIXED_SMC=1): 单 SMC0, num_smc=1,
    //     intlv 无关(仅 id=0 执行, 零偏移, gr_base 即全局地址)。
    // 默认值按 demo 内存规划: in0=0x0000_0000  in1=0x1000_0000  out0=0x7000_0000
    // HBM 镜像写全局分段文件(memory_init_in/_oth.hex + mul_addr_map.json),
    // 由 host 侧 runner 按绝对地址加载; RTL TB 的 $readmemh 稠密加载
    // 不兼容此模式(RTL 仿真请用默认窗口模式)。
    bool     use_fixed_addr{false};
    bool     fixed_smc8{true};
    uint64_t in_base{0x00000000ULL};
    uint64_t oth_base{0x10000000ULL};
    uint64_t out_base{0x70000000ULL};

    uint32_t elems_per_word() const {
        return dtype == op::MulDataType::FP16 ? 8u : 4u;
    }
    bool is_scalar() const { return mode == SCALAR; }
    bool is_bcast()  const { return mode == BCAST; }

    // resident other 区总大小(word): other_cycle*other_words 向上取整到 256W(4KB) 倍数。
    // 与 LsuOpBase::seg_stride_bytes 的 bulk 策略同式, 保证 out_base 2048B 对齐,
    // 避免 256B 子 burst 骑跨 4K 边界(case5 实测: 越界拍地址回卷到页首)。
    uint32_t other_region_words() const {
        const uint32_t raw = other_cycle * other_words;
        return (raw + 255u) / 256u * 256u;
    }

    // 解析 MUL_CASE / MUL_TILES_PER_SIM / MUL_BASE_TILE(+ MUL_DTYPE 预留)。
    // 返回 false 时 err 给出可读原因; MUL_CASE 未设时 spec.case_id=0 直接通过。
    static bool from_env(MulCaseSpec& spec, std::string& err);
};

class MulLsuOp : public LsuOpBase {
public:
    MulLsuOp() = default;
    ~MulLsuOp() override = default;

    std::string get_name() const override { return "mul"; }

    std::vector<op::IqInstructionFile> generate_compute_iq_files() const override;

    void generate_golden_for_smc(
        uint8_t smc_id,
        const std::map<std::string, std::vector<uint8_t>>& input_datas,
        std::vector<uint8_t>& golden_out) const override;

    // MUL_CASE 流程: resident 区域布局的 HBM 预置(与 assemble_full_case_resident
    // 的 [input区 | other区 | output区] 偏移一致; gt = base + smc*M + j)。
    void generate_hbm_data(uint8_t smc_id, uint32_t seed,
                           std::vector<uint8_t>& hbm_bytes) const override;

    // MUL_CASE resident store 按 16W(256B) 分块: 每块 1 STB + 1 STBAXI(loops=0),
    // store 侧不再产生 IIC loops 展开链 —— 链尾残余 cru 在窗口切换时被重映射进
    // 下一窗口头部重放(上轮末值)、本轮尾部无处落盘, 即 prefill 轮边界丢数根因
    // (10-26 issue; 与 09-17 Problem A IQ25 死锁、09-29 板上 M>1 丢数同源)。
    // 对齐 matmul_f16 的免病模式(每 tile 全 loops=0 单 burst 序列, 500 tile 零
    // 复位位级干净)。case 0 经典路径不启用(0=整块)。
    uint16_t resident_store_chunk_words() const override {
        return spec_.case_id != 0 ? 16u : 0u;
    }

    // 固定地址模式: resident 三区基址改由 spec 配置(默认紧排公式见基类)。
    uint64_t resident_in_base(uint32_t M, uint16_t in_words) const override;
    uint64_t resident_oth_base(uint32_t M, uint16_t in_words) const override;
    uint64_t resident_out_base(uint32_t M, uint16_t in_words,
                               uint32_t other_region_words) const override;
    // 固定地址 8-SMC 切片模式: 三区各自的 SMC 间步长(基类默认=窗口 0x1000_0000)。
    uint64_t resident_in_intlv(uint32_t M, uint16_t in_words) const override;
    uint64_t resident_oth_intlv(uint32_t M, uint16_t oth_words) const override;
    uint64_t resident_out_intlv(uint32_t M, uint16_t out_words) const override;
    // 固定地址模式: HBM 镜像写全局分段文件 + mul_addr_map.json(8 SMC 切片
    // 拼成一张全局图, 逐 SMC 累积、末个 SMC 落盘); 默认模式走基类单文件。
    bool write_hbm_image(uint8_t smc, const std::vector<uint8_t>& hbm_data,
                         const std::string& hbm_init_dir) const override;

    static LsuComputeDesc default_compute_desc();
    // MUL_CASE 流程的 desc(tile/other 段大小来自 spec)
    static LsuComputeDesc case_compute_desc(const MulCaseSpec& spec);

    void set_case_spec(const MulCaseSpec& s) { spec_ = s; }
    const MulCaseSpec& case_spec() const { return spec_; }

    // 生成 case 工件:
    //   expected_tiles.bin  本次仿真全部 tile 槽位(smc*M+j 序)的期望输出
    //   mul_case_meta.json  布局参数(verify_mul_tiles.py 用)
    //   llama_verify.env    smsim post 钩子(post 按 LLAMA_VERIFY_TYPE=mulcase 分流)
    bool write_case_artifacts(const std::string& case_root, uint32_t seed,
                              uint32_t sim_index) const;

private:
    MulCaseSpec spec_;

    // 固定地址切片模式(8 SMC 共享全局张量)判定。
    bool slice_mode() const { return spec_.use_fixed_addr && spec_.fixed_smc8; }
    // write_hbm_image 的全局镜像累积缓冲(smc==0 初始化, smc==num_smc-1 落盘)。
    mutable std::vector<uint8_t> fx_in_acc_;
    mutable std::vector<uint8_t> fx_oth_acc_;

    // 确定性数据源: 数据只依赖 (seed, 全局 tile 号/行号, 流类别)。
    // HBM 预置与期望模型共用同一套推导, 保证自洽。
    // 输入/other 均为 FP16 lane 数组(word w 的 lane l 在 [w*8+l])。
    void tile_input_lanes(uint32_t gt, uint32_t seed,
                          std::vector<uint16_t>& lanes) const;
    void tile_other_lanes(uint32_t gt, uint32_t seed,
                          std::vector<uint16_t>& lanes) const;
    // HBM other 段内容(other_words 个 word 的 lane 数组), generate_hbm_data 铺段用;
    // tile_other_lanes 由它按 other_word 复读展开成整 tile。
    void other_segment_lanes(uint32_t gt, uint32_t seed,
                             std::vector<uint16_t>& lanes) const;
    // compute 侧 other 读 word 映射: SCALAR 固定 word0(LOOP INC=0),
    // BCAST 每 bcast_period word 回绕(两级 EMBED), 其余顺序。
    uint32_t other_word(uint32_t w) const {
        if (spec_.is_scalar()) return 0;
        if (spec_.is_bcast())  return w % spec_.bcast_period;
        return w;
    }
    void tile_expected_bytes(uint32_t gt, uint32_t seed,
                             std::vector<uint8_t>& out) const;
    uint16_t row_scalar_bits(uint32_t row, uint32_t seed) const;
    void row_block_lanes(uint32_t row, uint32_t seed,
                         std::vector<uint16_t>& lanes) const;
    void in1_full_lanes(uint32_t seed, std::vector<uint16_t>& lanes) const;
};

} // namespace lsu
} // namespace aiacc

#endif // MUL_LSU_OP_V2_H
