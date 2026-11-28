#ifndef SELECT_INT_LSU_OP_V2_H
#define SELECT_INT_LSU_OP_V2_H

#include "../lsu_op_base.h"
#include "../../op/select_int/select_int_op.h"

namespace aiacc {
namespace lsu {

class SelectIntLsuOp : public LsuOpBase {
public:
    SelectIntLsuOp() = default;
    ~SelectIntLsuOp() override = default;

    std::string get_name() const override { return "select_int"; }

    void set_source_offset_words(uint16_t words) { source_offset_words_ = words; }
    uint16_t source_offset_words() const { return source_offset_words_; }

    void set_dtype(app::AppDataType dtype) { dtype_ = dtype; }
    app::AppDataType dtype() const { return dtype_; }

    void set_output_bytes(uint32_t bytes) { output_bytes_ = bytes; }
    uint32_t output_bytes() const { return output_bytes_; }

    std::vector<op::IqInstructionFile> generate_compute_iq_files() const override;

    void generate_golden_for_smc(
        uint8_t smc_id,
        const std::map<std::string, std::vector<uint8_t>>& input_datas,
        std::vector<uint8_t>& golden_out) const override;

    // 基类默认 generate_hbm_data 是跨数量级随机 fp32，无法表达 int32/fp16 dtype；
    // 自包含覆写（不依赖基类 per-port 回调钩子，公共基类保持纯净）。
    void generate_hbm_data(uint8_t smc_id, uint32_t seed,
                           std::vector<uint8_t>& hbm_bytes) const override;

    static LsuComputeDesc default_compute_desc(uint16_t input_words = 96,
                                               uint16_t output_words = 32,
                                               uint16_t source_offset_words = 0);

private:
    // 填单个输入端口的数据（generate_hbm_data 的辅助；按 dtype_ 生成 fp16/int32/fp32）
    void fill_port_bytes(const PortInfo& port,
                         std::mt19937& rng,
                         std::vector<uint8_t>& out) const;

    uint16_t source_offset_words_{0};
    app::AppDataType dtype_{app::AppDataType::FLOAT32};
    uint32_t output_bytes_{0};
};

} // namespace lsu
} // namespace aiacc

#endif // SELECT_INT_LSU_OP_V2_H
