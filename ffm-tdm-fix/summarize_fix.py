import re, collections, json
R = collections.defaultdict(dict)
for l in open("evidence/matrix_fix.out"):
    m = re.match(r"(\w+) (\S+) (orig|new) opt=(\d) causal=(\d): rc=(\d+) (.*)", l)
    k, n, mode, o, c, rc, r = m.groups()
    g = re.search(r"err=(\S+) bad=(\d+) nan=(\d+) hash=(\w+)", r)
    R[(n, mode)][int(o)] = ("abort", None, None, None) if "invalid type" in r else (("ok", float(g[1]), int(g[2]), g[4]) if g else ("other " + r, None, None, None))
names = sorted({n for n, _ in R})
out = []
ok_all = True
for n in names:
    o, w = R[(n, "orig")], R[(n, "new")]
    aborts = sorted(i for i in o if o[i][0] == "abort")
    same = [i for i in range(8) if o[i][0] == "ok" and o[i][3] == w[i][3]]
    diff_hash_noclamp = [i for i in range(8) if i & 3 != 3 and o[i][3] != w[i][3]]
    pass_new = all(w[i][0] == "ok" for i in range(8))
    errs = [w[i][1] for i in range(8)]; bad = [w[i][2] for i in range(8)]
    base = w[0][1]
    out.append(dict(kernel=n, orig_abort=aborts, new_ok=pass_new, hash_equal_opts=same, hash_diff_noclamp=diff_hash_noclamp,
                    new_err_max=max(errs), new_err_opt0=base, new_bad_max=max(bad), ref_ok_orig0=o[0][2]))
    ok_all &= pass_new and not diff_hash_noclamp and aborts == [3, 7]
    print(f"{n:62s} orig aborts {aborts}  patched ok {pass_new}  bit-identical opts {same}  err(max over opts) {max(errs):.3g}  bad {max(bad)}")
print("ALL", ok_all)
json.dump(out, open("evidence/matrix_fix_summary.json", "w"), indent=1)
