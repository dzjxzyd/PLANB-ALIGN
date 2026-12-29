import json, os, glob, datetime as dt
R="/workspace/planb/"
f=lambda t: dt.datetime.utcfromtimestamp(t).strftime("%H:%M:%S")
for m in ("P","B0","B1","B1-noRet"):
    g=glob.glob(f"{R}results/runs/{m}/*.json"); t=[os.path.getmtime(x) for x in g]; s=[json.load(open(x))["train_seconds"] for x in g]
    print(m,len(g),"first done",f(min(t)),"last done",f(max(t)),"wall min",round((max(t)-min(t))/60,1),"sum train s",round(sum(s)),"peak gb",max(json.load(open(x))["peak_gb"] for x in g))
for m in ("B1","B1-noRet"):
    L=[json.loads(x) for x in open(f"{R}runs/{m}/log.jsonl")]
    L=[x for x in L if "steps_per_s" in x]
    a=[x for x in L if x["steps_per_s"]>4.2]
    print(m,"rows",len(L),"median steps/s when alone",sorted(x["steps_per_s"] for x in a)[len(a)//2],"tokens/s",sorted(x["tokens_per_s"] for x in a)[len(a)//2],"gpu_gb",max(x["gpu_gb"] for x in L),"total h", round(sum(200/x["steps_per_s"] for x in L)/3600,2), "first", L[0]["time"], "last", L[-1]["time"])
    print({k:L[-1][k] for k in L[-1]})
print("oldest file in logs", sorted((os.path.getmtime(x),x) for x in glob.glob(R+"logs/*"))[0:2], [f(os.path.getmtime(x)) for x in (R+"logs/install_torch.log",R+"logs/check_esm.log")])
