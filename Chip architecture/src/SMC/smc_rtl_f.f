// SMC RTL bundle — paths relative to this file (SMC/)
+incdir+.
+incdir+./common
+incdir+./define

common/IPR.sv
common/OPR.sv
common/full_adder.v
common/leading_zero_counter_fp16_m.v
common/leading_zero_counter_fp32_m.v
fp16mul/fp16mul.v
fp16mul/fp16tofp32_multiplier.v
fp32addtree5to1/fp32_adder_tree_final_pipeline_5to1.v
fp32addtree5to1/fp32_aligner_5to1.v
fp32addtree5to1/fp32_normalizer_rounder_5to1.v
fp32addtree5to1/fp32_packer_5to1.v
fp32addtree5to1/fp32_unpacker_5to1.v
fp32addtree5to1/wallace_tree_5_inputs_5to1.v
fp32addtree8to1/fp32_adder_tree_8_inputs_pipeline_8to1.v
fp32addtree8to1/fp32_aligner_8to1.v
fp32addtree8to1/fp32_normalizer_rounder_8to1.v
fp32addtree8to1/fp32_packer_8to1.v
fp32addtree8to1/fp32_unpacker_8to1.v
fp32addtree8to1/wallace_tree_8_inputs_8to1.v
fpadd/fp_add_core.v
fpadd/fp16_adder_pipeline.v
fpadd/fp32_adder_pipeline.v
fpadd/fp_adder_rtl.v
fpmul/fpmul.v
fpto_int/fpto_int.v
fpto_int/fpto_int_array.v
fptofp/fp16_to_fp16.v
fptofp/fp16_to_fp32.v
fptofp/fp32_to_fp16.v
fptofp/fp32_to_fp32.v
fptofp/fptofp_array.v
int8tofp16/int8_to_fp16.v
int8tofp16/int8_to_fp16_array.v
int_to_int/int_to_int.v
int_to_int/int_to_int_array.v
intadd/add32.v
intadd/add32_comb.v
intadd/add8.v
intadd/add8_comb.v
intadd/intadd.v
inttofp/int2fp16.v
inttofp/int2fp32.v
inttofp/int32tofp16.v
inttofp/inttofp.v
logical/logical.v
shift_down/shift_down.v
shift_up/shift_up.v
user_register/bank_sram.v
user_register/user_register.v
RtoVR/RtoVR.v

// data shuffle (moved from data_engine/ds)
ds/rtl/reshape/ds_reshape_engine.v
ds/rtl/transpose/ds_transpose_engine.v
ds/rtl/top/ds_stream_router.v
ds/rtl/control/ds_inst_decoder.v
ds/rtl/control/ds_inst_manager.v
ds/rtl/top/data_shuffle.v
ds/rtl/transpose/ram_wrapper.v

// stb side (moved from data_engine/stb_ldb/stb)
stb/stb_top.v
stb/stb_ur_axi_conv.v

// ldb side (moved from data_engine/stb_ldb/ldb)
ldb/ldb_top.v
ldb/ldb_ur_axi_conv.v

// SMC array integration (moved from data_engine)
SMC_ALL.sv
