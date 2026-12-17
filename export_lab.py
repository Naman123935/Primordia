"""Export a network-free, local, live dashboard with trained weights."""
import json
from pathlib import Path
import vision
import revisit
from lab import Lab, HTML


def build():
    lab = Lab()
    maps = []
    for episode in range(1,81):
        lab.reset(episode)
        maps.append(dict(seed=lab.seed,stones=lab.stones,**lab.world.view()))
    bundle = dict(recurrent={k:v.tolist() for k,v in revisit.load().items()},
                  penalty=revisit.PENALTY,maps=maps,weights=[w.tolist() for w in lab.weights],
                  training=lab.training,palette=[vision.FLOOR,vision.EDGE,vision.BERRY,
                                                 vision.PEBBLE,vision.BODY])
    html = HTML.read_text(encoding="utf-8-sig")
    js = HTML.with_name("offline.js").read_text(encoding="utf-8-sig")
    html = (html[:html.index("let seq=0;")] + "const bundle="+json.dumps(bundle)+";\n"+js+
            html[html.index("$('pause').onclick"):html.index("async function poll()")]+
            "draw();</script></html>")
    html = html.replace("Weights stay fixed during live simulation.",
                        "Live inference · frozen weights. Browser dynamics use a separate random stream.")
    target = Path(__file__).with_name("Primordia.html")
    target.write_text(html,encoding="utf-8")
    print(target)


if __name__ == "__main__":
    build()
