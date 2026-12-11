"""Writes data/stories.txt: a small original story corpus (deterministic, public to anyone)."""
import random
r=random.Random(2026)
names=["mina","tavo","luma","pip","nori","kai","sela","bram"]
things=["kite","boat","lantern","drum","map","seed","bell","robot"]
colors=["red","blue","green","tiny","old","shiny","soft","loud"]
places=["garden","hill","river","market","forest","beach","barn","bridge"]
verbs=["found","made","fixed","lost","saw","kept"]
ends=["laughed","sang","smiled","clapped","danced"]
tmpl=[
 "{n} {v} a {c} {t} in the {p}. then {n} ran to the {p2} and showed it to {n2}. {n2} {e} and said, \"what a {c} {t}!\"",
 "one day, {n} and {n2} went to the {p}. they {v} a {c} {t}. it was the best day, and they {e}.",
 "{n} had a {c} {t}. every morning {n} took it to the {p}. when the sun went down, {n} {e} and went home.",
 "in the {p} lived {n}. {n} {v} a {c} {t} near the {p2}. {n2} came by, {e}, and said, \"can i see it?\"",
]
out=[]
for _ in range(450):
    t=r.choice(tmpl)
    d=dict(n=r.choice(names),n2=r.choice(names),v=r.choice(verbs),c=r.choice(colors),t=r.choice(things),p=r.choice(places),p2=r.choice(places),e=r.choice(ends))
    out.append(t.format(**d))
open("data/stories.txt","w").write("\n".join(out)+"\n")
