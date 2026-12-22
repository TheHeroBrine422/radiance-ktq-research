#!/usr/bin/env python3
"""cover.py ISA.json OUT.tsv: which vector instructions the search space covers, as what, and why the others are out."""
import json, sys, re, collections
T = json.load(open(sys.argv[1])); same = {}
def S(names, op): [same.__setitem__('V_' + n, op) for n in names.split()]
S('ADD_NC_U32 ADD_NC_I32 ADD_CO_U32', 'ADD'); S('SUB_NC_U32 SUBREV_NC_U32 SUB_NC_I32 SUB_CO_U32 SUBREV_CO_U32', 'SUB'); S('MUL_U32_U24', 'MULLO24'); S('MUL_HI_U32_U24', 'MULHI24'); S('MUL_I32_I24', 'MULI24'); S('MUL_HI_I32_I24', 'MULHII24'); S('MUL_LO_U32', 'MULLO32'); S('MUL_HI_U32', 'MULHI32'); S('MUL_HI_I32', 'MULHII32')
S('AND_B32', 'AND'); S('OR_B32', 'OR'); S('XOR_B32 XNOR_B32 NOT_B32', 'XOR'); S('LSHLREV_B32', 'SHL'); S('LSHRREV_B32', 'SHR'); S('ASHRREV_I32', 'ASR'); S('MIN_U32', 'MINU'); S('MAX_U32', 'MAXU'); S('MIN_I32', 'MINI'); S('MAX_I32', 'MAXI'); S('BFREV_B32', 'BFREV'); S('CLZ_I32_U32', 'CLZ'); S('CTZ_I32_B32', 'CTZ'); S('CLS_I32', 'CLS'); S('BCNT_U32_B32', 'BCNT'); S('SAT_PK_U8_I16', 'SATPKU8'); S('BFM_B32', 'BFM'); S('CVT_PK_U16_U32', 'CVTPKU16'); S('CVT_PK_I16_I32', 'CVTPKI16')
S('MAD_U32_U24', 'MAD24'); S('MAD_I32_I24', 'MADI24'); S('BFE_U32', 'BFE'); S('BFE_I32 CVT_I32_I16', 'BFEI'); S('CVT_U32_U16', 'BFE'); S('BFI_B32', 'BFI'); S('LERP_U8', 'LERP'); S('ALIGNBIT_B32', 'ALIGNBIT'); S('ALIGNBYTE_B32', 'ALIGNBYTE'); S('MIN3_U32', 'MIN3U'); S('MAX3_U32', 'MAX3U'); S('MED3_U32', 'MED3U'); S('MIN3_I32', 'MIN3I'); S('MAX3_I32', 'MAX3I'); S('MED3_I32', 'MED3I'); S('MAXMIN_U32', 'MAXMINU'); S('MINMAX_U32', 'MINMAXU'); S('MAXMIN_I32', 'MAXMINI'); S('MINMAX_I32', 'MINMAXI')
S('SAD_U8', 'SADU8'); S('SAD_HI_U8', 'SADHIU8'); S('SAD_U16', 'SADU16'); S('SAD_U32', 'SADU32'); S('MSAD_U8', 'MSADU8'); S('XOR3_B32', 'XOR3'); S('PERM_B32', 'PERM'); S('XAD_U32', 'XAD'); S('LSHL_ADD_U32', 'LSHLADD'); S('ADD_LSHL_U32', 'ADDLSHL'); S('ADD3_U32', 'ADD3'); S('LSHL_OR_B32', 'LSHLOR'); S('AND_OR_B32', 'ANDOR'); S('OR3_B32', 'OR3'); S('DOT4_U32_U8', 'DOT4U'); S('DOT4_I32_IU8', 'DOT4I / DOT4UI'); S('DOT8_U32_U4', 'DOT8U'); S('DOT8_I32_IU4', 'DOT8I / DOT8UI'); S('MAD_U32_U16', 'MADU32U16'); S('MAD_I32_I16', 'MADI32I16')
S('ADD_NC_U16 ADD_NC_I16', 'ADD16'); S('SUB_NC_U16 SUB_NC_I16', 'SUB16'); S('MUL_LO_U16', 'MUL16'); S('AND_B16', 'AND16'); S('OR_B16', 'OR16'); S('XOR_B16 NOT_B16', 'XOR16'); S('LSHLREV_B16', 'SHL16'); S('LSHRREV_B16', 'SHR16'); S('ASHRREV_I16', 'ASR16'); S('MIN_U16', 'MINU16'); S('MAX_U16', 'MAXU16'); S('MIN_I16', 'MINI16'); S('MAX_I16', 'MAXI16'); S('MAD_U16 MAD_I16', 'MAD16'); S('MOV_B16', 'ADD16 (zero addend)'); S('MIN3_U16', 'MIN3U16'); S('MAX3_U16', 'MAX3U16'); S('MED3_U16', 'MED3U16'); S('MED3_I16', 'MED3I16'); S('MIN3_I16', 'MIN3I16'); S('MAX3_I16', 'MAX3I16')
S('PK_MAD_U16 PK_MAD_I16', 'PKMAD'); S('PK_MUL_LO_U16', 'PKMUL'); S('PK_ADD_U16 PK_ADD_I16', 'PKADD'); S('PK_SUB_U16 PK_SUB_I16', 'PKSUB'); S('PK_LSHLREV_B16', 'PKSHL'); S('PK_LSHRREV_B16', 'PKSHR'); S('PK_ASHRREV_I16', 'PKASR'); S('PK_MIN_U16', 'PKMINU'); S('PK_MAX_U16', 'PKMAXU'); S('PK_MIN_I16', 'PKMINI'); S('PK_MAX_I16', 'PKMAXI')
S('PK_ADD_F16', 'PKADDF'); S('PK_MUL_F16', 'PKMULF'); S('PK_FMA_F16 PK_FMAC_F16', 'PKFMAF'); S('PK_MIN_NUM_F16 PK_MINIMUM_F16', 'PKMINF'); S('PK_MAX_NUM_F16 PK_MAXIMUM_F16', 'PKMAXF'); S('DOT2_F32_F16', 'DOT2F16, terminal F2'); S('DOT2_F32_BF16', 'DOT2BF16, terminal B2'); S('ADD_F32', 'ADDF'); S('SUB_F32 SUBREV_F32', 'ADDF (sign in the constant)'); S('MUL_F32', 'MULF'); S('FMA_F32 FMAC_F32 FMAAK_F32 FMAMK_F32', 'FMAF, terminal F32'); S('FRACT_F32', 'FRACT'); S('CVT_F32_U32', 'CVTFU32'); S('CVT_F32_I32', 'CVTFI32'); [S(f'CVT_F32_UBYTE{i}', f'CVTUB{i}') for i in range(4)]; S('SIN_F32 COS_F32', 'SINF'); S('LOG_F32', 'LOGF'); S('EXP_F32', 'EXPF'); S('SQRT_F32', 'SQRTF'); S('RCP_F32 RCP_IFLAG_F32', 'RCPF'); S('LDEXP_F32', 'LDEXPF'); S('FREXP_MANT_F32', 'FREXPM'); S('FMA_MIX_F32', 'FMAMIX, terminal F16')
S('DOT4_F32_FP8_FP8 DOT4_F32_BF8_BF8 DOT4_F32_FP8_BF8 DOT4_F32_BF8_FP8', 'terminals E8 / G8 (one-step level only)')
def why(n):
    if n.startswith('V_CMP'): return 'compare: writes a mask, not a value'
    if 'F64' in n: return '64-bit float: 32 issue slots'
    if n.startswith('V_DUAL'): return 'the same operations, paired (a cost question, not a new function)'
    if 'WMMA' in n: return 'matrix product: the consumer, not a decode step'
    if re.search('READ|WRITELANE|PERMLANE|MOVREL|SWAP|INTERP|DIV_|NOP|PIPEFLUSH|V_S_|MBCNT', n): return 'lane, register-index or bookkeeping instruction'
    if 'CNDMASK' in n or 'CO_CI' in n: return 'needs a mask made by another instruction: never within two steps'
    if n in ('V_MOV_B32',): return 'identity'
    if 'MQSAD' in n or 'QSAD' in n: return 'four sums for four slots: v_sad_u8 four times'
    if '64' in n or n.startswith('V_MAD_CO'): return '64-bit result: 2 or 4 slots'
    if 'CUBE' in n: return 'float cube-map helper: not tried'
    if 'F16' in n or 'BF16' in n or 'FP8' in n or 'BF8' in n: return 'one-lane f16 / conversion form: not tried (its packed or f32 form is in where one exists)'
    if 'F32' in n: return 'other f32 form (rounding, min / max / med, conversion): not tried'
    return 'not tried'
C = collections.Counter(); n_in = 0
with open(sys.argv[2], 'w') as f:
    f.write('instruction\tsearch op\twhy not\n')
    for t in sorted(T, key=lambda t: t['n']):
        n = t['n']; o = same.get(n); n_in += o is not None; C['in' if o else why(n)] += 1; f.write(f"{n}\t{o or ''}\t{'' if o else why(n)}\n")
print(len(T), 'instructions,', n_in, 'in the space'); [print(f"{v:4d} {k}") for k, v in C.most_common()]
ig = [t['n'] for t in T if not t['n'].startswith('V_CMP') and any(x in t['n'] for x in ('U32', 'I32', 'B32', 'U16', 'I16', 'B16', 'U24', 'I24', 'U8', 'IU4', 'U4')) and same.get(t['n']) is None]; print('integer ones left out:', ' '.join(ig))
