#!/usr/bin/env python3
"""isatab.py XML OUT.json: every V_ instruction of AMD's RDNA4 XML with its default operands, encodings and literal rule."""
import sys, json, xml.etree.ElementTree as E
r = E.parse(sys.argv[1]).getroot(); T = []
for i in r.findall('.//Instructions/Instruction'):
    n = i.findtext('InstructionName')
    if not n.startswith('V_'): continue
    enc = [(e.findtext('EncodingName'), e.findtext('EncodingCondition')) for e in i.findall('.//InstructionEncoding')]; best = None
    for pref in ('ENC_VOP3P', 'ENC_VOP3', 'VOP3_SDST_ENC', 'ENC_VOP2', 'ENC_VOP1', 'ENC_VOPC', 'VOPDXY', ''):
        c = [e for e in i.findall('.//InstructionEncoding') if e.findtext('EncodingName').startswith(pref) and e.findtext('EncodingCondition') == 'default']
        if c: best = c[0]; break
    if best is None: best = i.find('.//InstructionEncoding')
    ops = [dict(f=o.findtext('FieldName'), d='o' if o.get('Output') == 'true' and o.get('Input') != 'true' else 'io' if o.get('Output') == 'true' else 'i', imp=o.get('IsImplicit') == 'true', fmt=o.findtext('DataFormatName'), t=o.findtext('OperandType'), sz=int(o.findtext('OperandSize') or 0)) for o in best.findall('.//Operand')]
    T.append(dict(n=n, desc=' '.join((i.findtext('Description') or '').split()), enc=best.findtext('EncodingName'), encs=sorted({e for e, _ in enc}), lit=any('LITERAL' in e for e, _ in enc), alias=[a.text for a in i.findall('.//AliasedInstructionNames/InstructionName')], ops=ops, grp=i.findtext('.//FunctionalSubgroups/Subgroup')))
json.dump(T, open(sys.argv[2], 'w'), indent=0)
print(len(T)); import collections; print(collections.Counter(t['enc'] for t in T)); print(collections.Counter((o['t'], o['sz']) for t in T for o in t['ops']))
