// SMI/SMC CRU (instruction/control) widths central include.
// Keep this file under filelist coverage (full_system_all.f -> smi/smi_rtl.f has +incdir+.)
//
// Relationship to rtl/smi/smi_iq.v (BIT_CODE + WR_INST_WIDTH):
//   BIT_CODE  : micro-op / CODE field width per IQ (smi_iq.v ~L34-54)
//   WR_INST_WIDTH = 41 + BIT_CODE            (IQ 0..23, 28..93)  smi_iq.v L85
//               = 50 + BIT_CODE            (IQ 24..27 STB/LDB)      smi_iq.v L85
//
// Mapping in this file:
//   CRU_*_W        ~= BIT_CODE     (control bus to SMC; smi_top slices iq_inst[CRU_W-1:0])
//   SMI_IQ_WIDTH_*  = WR_INST_WIDTH (packed iq_wri_data_all slot; dispatcher/top W/OFF)
//
// So for most IQs:  SMI_IQ_WIDTH_n = 41 + CRU_n
// STB/LDB (24..27): SMI_IQ_WIDTH_n = 50 + CRU_n
// IQ28..91 slots remain 48 bits for software ABI compatibility.
// IQ68..70 use CODE[5:0] for VIN0/VIN1/VOUT0; CODE[6] is reserved.
//
// Exceptions / notes:
//   - SHIFTDN (IQ15): BIT_CODE=CRU_SHIFTDN_CTRL_W=7; SMI_IQ_WIDTH_15=48 (41+7).
//   - IQ92 (DS): BIT_CODE=CRU_DS_W=39; o_cru_ds[38:0] to SMC data_shuffle (not shiftdn).
//   - IQ93 (SMI_DS_T): BIT_CODE=SMI_DS_T_IQ_CODE_W=5; local cri_ds_t[4:0] to smi_ds_t (no SMC CRU).
//   - CRD_* widths are downstream feedback only; do not use for CRU output sizing.

`ifndef SMI_IQ_CRU_WIDTHS_VH
`define SMI_IQ_CRU_WIDTHS_VH

// -----------------------------
// Common small CRU fields
// -----------------------------
`define CRU_VIN_W          6
`define CRU_VOUT_W         6

// -----------------------------
// IQ 0..13 compute — CRU=BIT_CODE, SMI_IQ_WIDTH=41+CRU
// -----------------------------
`define CRU_INTADD_W               18   // IQ0  BIT_CODE=13+5
`define SMI_IQ_WIDTH_0              59   // 41+18

`define CRU_INT8TOFP16_W            7   // IQ1  BIT_CODE=2+5
`define SMI_IQ_WIDTH_1              48   // 41+7

`define CRU_FP16MUL_W               8   // IQ2  BIT_CODE=8
`define SMI_IQ_WIDTH_2              49   // 41+8

`define CRU_FP16MUL_S0123_W         7   // IQ3  BIT_CODE=7
`define SMI_IQ_WIDTH_3              48   // 41+7

`define CRU_FP16MUL_S4567_W         9   // IQ4  BIT_CODE=9
`define SMI_IQ_WIDTH_4              50   // 41+9

`define CRU_FP32ADDTREE5TO1_W       7   // IQ5  BIT_CODE=2+5
`define SMI_IQ_WIDTH_5              48   // 41+7

`define CRU_FP32ADDTREE8TO1_W       8   // IQ6  BIT_CODE=3+5
`define SMI_IQ_WIDTH_6              49   // 41+8

`define CRU_FPMUL_W                 8   // IQ7  BIT_CODE=3+5
`define SMI_IQ_WIDTH_7              49   // 41+8

`define CRU_FPADD_W                10   // IQ8  BIT_CODE=5+5
`define SMI_IQ_WIDTH_8              51   // 41+10

`define CRU_FPTOFP_W               10   // IQ9  BIT_CODE=5+5
`define SMI_IQ_WIDTH_9              51   // 41+10

`define CRU_INTTOINT_W             12   // IQ10 BIT_CODE=7+5
`define SMI_IQ_WIDTH_10             53   // 41+12

`define CRU_FPTOINT_W              10   // IQ11 BIT_CODE=5+5
`define SMI_IQ_WIDTH_11             51   // 41+10

`define CRU_INTTOFP_W              11   // IQ12 BIT_CODE=6+5
`define SMI_IQ_WIDTH_12             52   // 41+11

`define CRU_LOGIC_W                11   // IQ13 BIT_CODE=6+5
`define SMI_IQ_WIDTH_13             52   // 41+11

// -----------------------------
// IQ 14..15 shifter
// -----------------------------
`define CRU_SHIFTUP_IQ_W          135   // IQ14 BIT_CODE=130+5
`define SMI_IQ_WIDTH_14            176   // 41+135

`define CRU_SHIFTDN_CTRL_W          7   // IQ15 BIT_CODE; o_cru_shiftdn to SMC
`define SMI_IQ_WIDTH_15             48   // 41+7

// -----------------------------
// IQ 16..23 UR — CRU=BIT_CODE, SMI_IQ_WIDTH=41+CRU
// -----------------------------
`define CRU_URRD_W                 17   // IQ16..19 BIT_CODE=12+5
`define SMI_IQ_WIDTH_16             58   // 41+17
`define SMI_IQ_WIDTH_17             58   // 41+17
`define SMI_IQ_WIDTH_18             58   // 41+17
`define SMI_IQ_WIDTH_19             58   // 41+17

`define CRU_URWR_W                 33   // IQ20..23 BIT_CODE=28+5
`define SMI_IQ_WIDTH_20             74   // 41+33
`define SMI_IQ_WIDTH_21             74   // 41+33
`define SMI_IQ_WIDTH_22             74   // 41+33
`define SMI_IQ_WIDTH_23             74   // 41+33

// -----------------------------
// IQ 24..27 STB/LDB — CRU=BIT_CODE, SMI_IQ_WIDTH=50+CRU
// -----------------------------
`define CRU_STB_W                  50   // IQ24 BIT_CODE=50
`define SMI_IQ_WIDTH_24            100   // 50+50

`define CRU_STB_AXI_W             102   // IQ25 BIT_CODE=102
`define SMI_IQ_WIDTH_25            152   // 50+102

`define CRU_LDB_W                  56   // IQ26 BIT_CODE=56
`define SMI_IQ_WIDTH_26            106   // 50+56

`define CRU_LDB_AXI_W             104   // IQ27 BIT_CODE=104
`define SMI_IQ_WIDTH_27            154   // 50+104

// -----------------------------
// IQ 28..91 packed slots — uniform BIT_CODE=7, WR=48
// 28..66 RtoVR, 67 reserved, 68..70 VIN/VOUT, 71..91 reserved.
// -----------------------------
`define RTOVR_OUT_CH               40
`define RTOVR_BITS_PER_OUT          7   // BIT_CODE for RtoVR
`define SMI_IQ_WIDTH_RTOVR          48   // 41+7
`define CRU_RTOVR_W               (`RTOVR_OUT_CH*`RTOVR_BITS_PER_OUT)

// -----------------------------
// IQ 92 DS — SMC data_shuffle cru_ds[38:0]
// -----------------------------
`define CRU_DS_W                   39   // IQ92 BIT_CODE; o_cru_ds upstream micro-op
`define SMI_IQ_WIDTH_92             80   // 41+39

// -----------------------------
// IQ 93 SMI_DS_T — local CRI (smi_ds_t.cri_ds_t), not SMC cru_ds
// -----------------------------
`define SMI_DS_T_IQ_CODE_W          5   // IQ93 BIT_CODE in smi_iq
`define CRI_DS_T_W                  5   // cri_ds_t[4:0] == full CODE field
`define SMI_IQ_WIDTH_93             46   // 41+5

// -----------------------------
// SMC-side packed CRU_UR width (SMC_ALL combined UR control bus)
// 4x UR-RDATA (IQ16..19) + 4x UR-WDATA (IQ20..23); pack order in aiacc_top_f.v:
//   cru_ur = {urrd3, urrd2, urrd1, urrd0, urwr3, urwr2, urwr1, urwr0}
// -----------------------------
`define CRU_UR_W                  (4*(`CRU_URRD_W)+4*(`CRU_URWR_W))

// -----------------------------
// CRD (downstream feedback) widths
// -----------------------------
`define CRD_SHIFTDN_W             129

// -----------------------------
// Helper macros for ranges
// -----------------------------
`define W_RANGE(W)                [(W-1):0]

`endif // SMI_IQ_CRU_WIDTHS_VH
