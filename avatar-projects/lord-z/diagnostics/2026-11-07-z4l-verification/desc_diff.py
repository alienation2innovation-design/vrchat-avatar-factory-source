import difflib, json, re, sys
from pathlib import Path
from factory.avatar import capture_chain as CC
B = Path(r"C:/Projects/vrchat-avatar-factory/builds/_unity")
def classes(tag):
    got = []
    real = CC._prefab_classes
    CC._prefab_classes = lambda t: (got.append(real(t)) or got[-1])
    ident = CC.assembly_identity(B / ("lord-z-ship-%s" % tag))
    CC._prefab_classes = real
    return ident, got
tags = sys.argv[1:]
a_i, a = classes(tags[0]); b_i, b = classes(tags[1])
print("prefabs", len(a), len(b))
print("class diff", [k for k in set(a_i["classes"])|set(b_i["classes"]) if a_i["classes"].get(k)!=b_i["classes"].get(k)])
print("files differing", len(CC.assembly_diff(a_i, b_i)))
for f in CC.assembly_diff(a_i, b_i)[:40]: print("  ", f)
for n,(x,y) in enumerate(zip(a,b)):
    for k in x:
        if x[k]!=y[k]:
            xl,yl=x[k].split("\n"),y[k].split("\n")
            print("prefab#",n,"class",k,"lines",len(xl),len(yl))
            for i,(p,q) in enumerate(zip(xl,yl)):
                if p!=q:
                    ctx=[l for l in xl[max(0,i-12):i] if 'm_Name' in l or 'propertyPath' in l or 'target:' in l or 'm_GameObject' in l or 'Transform' in l]
                    print(" L",i,repr(p[:160]),"->",repr(q[:160])); print("    ctx",ctx[-3:])
