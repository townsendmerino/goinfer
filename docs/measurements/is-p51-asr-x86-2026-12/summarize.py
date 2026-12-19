import json,sys,re,glob,os
d=sys.argv[1]
def rows(n): return [r for r in map(json.loads,open(f"{d}/{n}.jsonl")) if not r["warm"]]
def g(n):
    rs=rows(n); S=lambda k:sum(r[k] for r in rs); ph={}
    for r in rs:
        for k,v in r["phases"].items(): ph[k]=ph.get(k,0)+v
    tot=S("total"); print(f"\n== {n} clips {len(rs)} procs {rs[0]['procs']} audio {S('sec'):.1f} s total {tot:.0f} ms")
    for k in ("mel","enc","prefill","steps"):
        if k in rs[0]: print(f"   {k:20s}{S(k):9.0f} {100*S(k)/tot:5.1f}%")
    for k,v in sorted(ph.items(),key=lambda x:(x[0].split('.')[0],-x[1])): print(f"     {k:18s}{v:9.0f} {100*v/tot:5.1f}%")
    if "windows" in rs[0]: print("   windows",S("windows"),"attempts",S("attempts"),"tokens",sum(len(r["tokens"]) for r in rs),"detect",rs[0]["detect"])
    else: print("   n_tok",S("n_tok"),"n_prompt",S("n_prompt"),"n_audio",S("n_audio"))
for n in ["small-gdef","small-g16","small-g8","small-g4","small-g1","qwen-gdef","qwen-g16","qwen-g8","qwen-g4","qwen-g1","turbo-gdef"]: g(n)
for n in ["small-p4","small3-p16","small3-p8","small3-p4","small3-p1","turbo-p4"]:
    print("\n==",n); 
    for l in open(f"{d}/{n}.log"):
        if re.search(r"(mel|sample|encode|decode|batchd|prompt|total|load) time",l): print("  ",l.split("timings:")[1].strip())
for n in ["qwen-p16","qwen3-p16","qwen3-p8","qwen3-p4","qwen3-p1"]:
    rs=rows(n); print("\n==",n,len(rs),"wall",round(sum(r["wall_ms"] for r in rs)),"prompt",round(sum(r["timings"]["prompt_ms"] for r in rs)),"gen",round(sum(r["timings"]["predicted_ms"] for r in rs)),"n",sum(r["timings"]["predicted_n"] for r in rs), "prompt_n",sum(r["timings"]["prompt_n"] for r in rs))
print("\nclips>1 window:",[(r["clip"],r["sec"],r["windows"],r["attempts"],round(r["total"])) for r in rows("small-gdef") if r["windows"]>1 or r["attempts"]>r["windows"]])
