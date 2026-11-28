#ifndef CAT_LSU_OP_V3_H
#define CAT_LSU_OP_V3_H

#include "../lsu_op_base.h"

namespace aiacc {
namespace lsu {

// Llama2 aten::cat along last dim via LDB/STB only (no RtoVR / FPMUL).
// One tile = 16 heads (fills one UR bank):
//   A/B: 16 * 64 FP16 = 128 UR words each
//   Y:   16 * 128 FP16 = 256 UR words = full bank
// Full token (32 heads) = 2 tiles (head_base=0 then 16).
// LDB EMBED program (per IQ LDB and LDBAXI):
//   INIT(EMBED=1, LOOPS=15, INC=...)
//   BODY_A(EMBED=0, INC_EMBED=1)   // 8-word half-head from A
//   BODY_B(EMBED=0, INC_EMBED=1, EMBED_END=1)
class CatLsuOp : public LsuOpBase {
public:
    CatLsuOp() = default;
    ~CatLsuOp() override = default;

    std::string get_name() const override { return "cat"; }

    std::vector<op::IqInstructionFile> generate_load_iq_files() const override;
    std::vector<op::IqInstructionFile> generate_compute_iq_files() const override;
    std::vector<op::IqInstructionFile> generate_store_iq_files() const override;
    bool skip_compute_stage() const override { return true; }  // Load+Store only

    void generate_golden_for_smc(
        uint8_t smc_id,
        const std::map<std::string, std::vector<uint8_t>>& input_datas,
        std::vector<uint8_t>& golden_out) const override;

    void generate_hbm_data(uint8_t smc_id, uint32_t seed,
                           std::vector<uint8_t>& hbm_bytes) const override;

    static LsuComputeDesc default_compute_desc();

    static constexpr uint32_t FP16_PER_WORD = 8;
    static constexpr uint32_t HEAD_DIM_HALF = 64;
    static constexpr uint32_t HEAD_DIM = 128;
    static constexpr uint32_t WORDS_PER_HALF = HEAD_DIM_HALF / FP16_PER_WORD; // 8
    static constexpr uint32_t WORDS_PER_FULL = HEAD_DIM / FP16_PER_WORD;       // 16
    static constexpr uint32_t HEADS = 16;  // one tile; Y fills bank
    static constexpr uint32_t A_WORDS = HEADS * WORDS_PER_HALF; // 128
    static constexpr uint32_t B_WORDS = HEADS * WORDS_PER_HALF; // 128
    static constexpr uint32_t Y_WORDS = HEADS * WORDS_PER_FULL; // 256
    static constexpr uint8_t UR_BANK = 3;
    static constexpr uint16_t LDB_UR_INC = 256;     // +16 UR words per head
    static constexpr uint16_t LDBAXI_GR_INC = 128;  // +128 DDR bytes per head
};

} // namespace lsu
} // namespace aiacc

#endif
