static int expert_match(const KernelRegistration *k){
    if(!k||!k->name)return -1;
#define SH "_ZN6strata7kernels49_GLOBAL__N__d91fdb7e_16_shared_expert_cu_0708558f"
    static const char *const names[]={
        "_ZN6strata7kernels27doorbell_publish_res_kernelEPKfPKiS4_iiiPfPiPji",
        "_ZN6strata7kernels47_GLOBAL__N__d061fa72_14_native_mmvq_cu_30eb090c34native_swiglu_quantize_q8_1_kernelEPKfS3_PNS1_8Q81BlockEi",
        SH "20native_swiglu_kernelEPKfS3_Pfi",
        SH "25sigmoid_scale_rows_kernelEPfPKfi",
        SH "30sigmoid_scale_rows_vec4_kernelEP6float4PKfi",
        "_ZN6strata7kernels46_GLOBAL__N__038c98a7_13_iq_kernels_cu_8289e10f20quantize_q8_1_kernelEPKfP10block_q8_1x",
        "_ZN6strata7kernels50_GLOBAL__N__fb9fa129_17_verify_kernels_cu_c77f32b419wait_flag_ge_kernelEPVKjj",
        "_ZN6strata7kernels23copy_from_mapped_kernelEP6float4PVKS1_x",
        "_ZN6strata7kernels50_GLOBAL__N__fb9fa129_17_verify_kernels_cu_c77f32b420wait_copy_i32_kernelEPVKjjPiPVKii",
        "_ZN6strata7kernels46_GLOBAL__N__038c98a7_13_iq_kernels_cu_8289e10f16native_gu_kernelILi13EEEvPKyPKiS6_S6_PK10block_q8_1NS0_18NativeExpertLayoutEPfSB_",
        "_ZN6strata7kernels46_GLOBAL__N__038c98a7_13_iq_kernels_cu_8289e10f26swiglu_q8_1_entries_kernelEPKfS3_PKiS5_iP10block_q8_1",
        "_ZN6strata7kernels46_GLOBAL__N__038c98a7_13_iq_kernels_cu_8289e10f18native_down_kernelILi13EEEvPKyPKiS6_S6_PK10block_q8_1NS0_18NativeExpertLayoutEPf",
        "_ZN6strata7kernels50_GLOBAL__N__fb9fa129_17_verify_kernels_cu_c77f32b418fetch_blobs_kernelEPKyPKiP5uint4xS3_",
        "_ZN6strata7kernels50_GLOBAL__N__fb9fa129_17_verify_kernels_cu_c77f32b418rebase_ptrs_kernelEPyPKiyxPKy",
        "_ZN6strata7kernels28copy_rows_from_mapped_kernelEP6float4PVKS1_xPKiS6_PVKjj",
        "_ZN6strata7kernels53_GLOBAL__N__ef8df648_20_s2_expert_grouped_cu_9e2602a815add_hits_kernelEPfPKfPKiS6_i",
        "_ZN6strata7kernels46_GLOBAL__N__e009b333_13_native_moe_cu_6cf9f62114combine_k_vec4ILb0ELb0EEEvPK6float4PKfS5_PS3_xS7_",
        "_ZN6strata7kernels46_GLOBAL__N__038c98a7_13_iq_kernels_cu_8289e10f22native_gu_multi_kernelILi23ELb0ELb0EEEvPKyPKiS6_S6_PK10block_q8_1NS0_18NativeExpertLayoutEPfSB_",
        "_ZN6strata7kernels46_GLOBAL__N__038c98a7_13_iq_kernels_cu_8289e10f18native_down_kernelILi12EEEvPKyPKiS6_S6_PK10block_q8_1NS0_18NativeExpertLayoutEPf",
        "_ZN6strata7kernels53_GLOBAL__N__9bcc87d0_20_native_gr_postops_cu_e479aa0e4postEPKfS3_S3_Pfiif",
        "_ZN6strata7kernels50_GLOBAL__N__3f637b80_17_native_gr_norm_cu_550e859b17weighted_rms_normILi1024EEEvPKfS4_Pfif",
        "_ZN6strata7kernels54_GLOBAL__N__c911f157_21_native_ple_postops_cu_20e0696011gate_kernelEPKfS3_Pff",
        "_ZN6strata7kernels54_GLOBAL__N__c911f157_21_native_ple_postops_cu_20e0696016broadcast_kernelEPKfS3_Pf",
        "_ZN6strata7kernels54_GLOBAL__N__c911f157_21_native_ple_postops_cu_20e0696020conv_residual_kernelEPKfS3_PKtS3_S3_PfS6_",
        "_ZN6strata7kernels38_GLOBAL__N__f5ed82d2_6_ple_cu_031bce6d22history_advance_kernelEPfPKf",
        "_ZN6strata7kernels46_GLOBAL__N__be6f9c07_13_native_qsa_cu_b9cf0d994gateEPKfS3_Pfii",
        "_ZN6strata7kernels50_GLOBAL__N__fb9fa129_17_verify_kernels_cu_c77f32b418argmax_rows_kernelEPKfiiiPNS1_6ArgRowEPfPi",
        "_ZN6strata7kernels50_GLOBAL__N__fb9fa129_17_verify_kernels_cu_c77f32b423logits_nonfinite_kernelEPKfiiPj",
        "_ZN6strata7kernels47_GLOBAL__N__5c048236_14_native_rope_cu_7790182816norm_rope_kernelILb0EEEvPKfiS4_PfiifffffffPKiS7_NS0_7RopeTabE",
        "_ZN6strata7kernels40_GLOBAL__N__1ee6c48a_8_kv_q8_cu_d6ef906319kv_append_q8_kernelILb1EEEvPaS3_PtS4_PKiS6_PKfS8_iiiNS0_11KvHostPoolsEiib",
        "_ZN6strata7kernels54_GLOBAL__N__b117042c_21_native_qsa_indexer_cu_a917396e6appendILb0EEEvPKfPKiiiiS4_fPfS7_S7_PiiffffffS6_NS0_7RopeTabE",
        "_ZN6strata7kernels46_GLOBAL__N__3b0b8c5f_13_qsa_select_cu_3fed58be25block_scores_multi_kernelEPKfS3_S3_PKiixPfbNS0_12QsaScoreRowsE",
        "_ZN6strata7kernels46_GLOBAL__N__3b0b8c5f_13_qsa_select_cu_3fed58be21block_topk_reg_kernelILi33EEEvPKfPKixxPi",
        "_ZN6strata7kernels51_GLOBAL__N__96d4f9cf_18_qsa_decode_attn_cu_1052447217attn_chunk_kernelILi1ELb0ELb0ELb0EEEvPKfNS0_12QsaAttnPoolsEPKiS7_iifPfS8_S8_iix",
        "_ZN6strata7kernels51_GLOBAL__N__96d4f9cf_18_qsa_decode_attn_cu_1052447217attn_merge_kernelEPKfS3_S3_iPfx",
        "_ZN6strata7kernels50_GLOBAL__N__fb9fa129_17_verify_kernels_cu_c77f32b429gdn_conv_commit_layers_kernelEPfxPKfxiPKi",
        "_ZN6strata7kernels50_GLOBAL__N__fb9fa129_17_verify_kernels_cu_c77f32b429gdn_step_commit_layers_kernelEPfxPKfxiS4_S4_xiiPKi",
        "_ZN6strata7kernels54_GLOBAL__N__b117042c_21_native_qsa_indexer_cu_a917396e13append_layersILb0EEEvPKfxPKiiiifNS0_16QsaIndexerLayersEiffffffS6_NS0_7RopeTabE",
        "_ZN6strata7kernels50_GLOBAL__N__fb9fa129_17_verify_kernels_cu_c77f32b419copy_indexed_kernelEPfPKfxPKix"
    };
#undef SH
    for(unsigned i=0;i<sizeof(names)/sizeof(*names);i++)if(!strcmp(k->name,names[i]))return (int)i;
    return -1;
}
static int expert_launch(int op,Dim7 grid,void **args,void *stream){
    typedef int(WINAPI *ExFn)(int,unsigned,unsigned,unsigned,void**,void*);
    ExFn run=DRIVER7(ExFn,arcExpertQ4);
    int rc=run?run(op,grid.x,grid.y,grid.z,args,stream):801;
    static int seen[96];
    if(!seen[op]++&&getenv("ARC07_GR_TRACE"))fprintf(stderr,"[arc07] expert op=%d status=%d\n",op,rc);
    return rc;
}
