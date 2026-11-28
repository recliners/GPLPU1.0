#ifndef ADD_LSU_OP_V3_H
#define ADD_LSU_OP_V3_H

#include "../lsu_op_base.h"
#include "../../op/add/add_op.h"

namespace aiacc {
namespace lsu {

struct AddLsuComputeConfig {
    op::AddDataType dtype{op::AddDataType::FP32};
    uint32_t n{1};
    uint32_t c{1};
    uint32_t h{1};
    uint32_t w{0};
    bool other_broadcast{false};
    bool override_other_bank{false};
    uint8_t other_bank{1};
    uint8_t other_addr{0};
    bool use_fptofp_other{false};
    uint32_t fptofp_source_words{0};
    uint8_t fptofp_source_bank{1};
    uint8_t fptofp_temp_bank{4};
    uint32_t add_start_delay_cycles{0};
};

class AddLsuOp : public LsuOpBase {
public:
    AddLsuOp() = default;
    ~AddLsuOp() override = default;

    std::string get_name() const override { return "FusedScaleAdd"; }

    std::vector<op::IqInstructionFile> generate_compute_iq_files() const override;

    void generate_golden_for_smc(
        uint8_t smc_id,
        const std::map<std::string, std::vector<uint8_t>>& input_datas,
        std::vector<uint8_t>& golden_out) const override;

    // Capture-driven cases set this before assemble_full_case(). When w is
    // zero, retain the legacy FP32 synthetic-case behavior.
    void set_compute_config(const AddLsuComputeConfig& config) {
        compute_config_ = config;
    }
    void set_compute_tile_words(uint16_t words) {
        compute_tile_words_ = words;
    }

    static LsuComputeDesc default_compute_desc();
    bool assemble_full_case_multistage() const;
    // FPGA/LLaMA resident layout: alpha is loaded once, then M independent
    // micro tiles execute from contiguous HBM input/other regions and store
    // into a contiguous output region.  Capture data is written by the
    // generator after this method creates the case skeleton and IQ stages.
    bool assemble_full_case_resident(uint32_t micro_tiles) const;

private:
    op::AddOpParams build_add_params_for_tile(uint16_t word_offset,
                                              uint16_t word_count) const;
    AddLsuComputeConfig compute_config_{};
    // The fused VIN0/VIN1/VOUT0 schedule is proven for one 128-bit word.
    // Split larger tensors into independent one-word compute stages so VIN0
    // can be reused for alpha and input without crossing adjacent words.
    uint16_t compute_tile_words_{1};
};

} // namespace lsu
} // namespace aiacc

#endif // ADD_LSU_OP_V3_H
