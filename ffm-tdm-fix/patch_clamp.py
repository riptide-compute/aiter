#!/usr/bin/env python3
"""Binary patch of the K/V offset clamp in AITER gfx1250 FMHA forward .co files (diagnostic).

The kernels keep a 64-bit running K (s[82:83]) / V (s[104:105]) byte offset whose high dword is
biased by 0x80000000 so that  s_add_co_ci_u32 s59, s7, s83  puts the tensor-descriptor type
(group0 bits 127:126 = 2) into the descriptor.  The clamp
    s_cmp_lt_u32 s83, 0x80000000 ; s_cselect_b64 s[82:83], 0, s[82:83]
writes an unbiased 0 into the high dword, i.e. type 0.  Replacement, same 12 bytes:
    s_bitcmp0_b32 s83, 31 ; s_cselect_b64 s[82:83], 0, s[82:83] ; s_bitset1_b32 s83, 31
usage: patch_clamp.py in.co out.co"""
import sys
b = bytearray(open(sys.argv[1], 'rb').read())
PATS = [  # (cmp hi reg, cselect_b64 dword, bitset1 s_hi dword)
    (83, bytes([0x80, 0x52, 0xd2, 0x98]), bytes([0x9f, 0x12, 0xd3, 0xbe])),
    (105, bytes([0x80, 0x68, 0xe8, 0x98]), bytes([0x9f, 0x12, 0xe9, 0xbe])),
]
n = 0
for hi, cs, bs in PATS:
    old = bytes([hi, 0xff, 0x0a, 0xbf, 0, 0, 0, 0x80]) + cs
    new = bytes([hi, 0x9f, 0x0c, 0xbf]) + cs + bs
    assert len(old) == len(new) == 12
    i = 0
    while (i := b.find(old, i)) >= 0:
        b[i:i + 12] = new; i += 12; n += 1
open(sys.argv[2], 'wb').write(b)
print(f"patched {n} clamp sites -> {sys.argv[2]}")
