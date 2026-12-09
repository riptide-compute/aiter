#!/usr/bin/env python3
"""Scan .co files for 's_cmp_lt_u32 sN, 0x80000000' (any SGPR) and print offset, following dword, file.
usage: scan_clamp.py <root>"""
import sys, os, re
for d, _, fs in os.walk(sys.argv[1]):
    for f in sorted(fs):
        if not f.endswith('.co'): continue
        b = open(os.path.join(d, f), 'rb').read()
        hits = [(m.start(), b[m.start()], b[m.start()+8:m.start()+12].hex()) for m in re.finditer(rb'[\x00-\x6f]\xff\x0a\xbf\x00\x00\x00\x80', b, re.S)]
        if hits: print(os.path.join(d, f), len(hits), [(hex(o), 's%d'%r, nx) for o, r, nx in hits][:20])
