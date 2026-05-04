import requests
import time

API = "http://localhost:8000"
USER = "test_user"

demos = [
    ("用户说他是一名程序员，在字节跳动做后端开发，主要用Python和Go", "semantic"),
    ("用户喜欢喝冰美式咖啡，每天早上都要来一杯", "semantic"),
    ("用户最近在学吉他，每天晚上练习30分钟", "episodic"),
    ("用户今天心情不太好，说工作压力比较大，经常加班到很晚", "episodic"),
    ("用户的生日是3月15日，是双鱼座", "semantic"),
    ("用户喜欢看科幻电影，最喜欢星际穿越和银翼杀手", "semantic"),
    ("用户昨天跑了5公里，说想坚持跑步减肥", "episodic"),
    ("用户养了一只橘猫叫小橘，已经养了两年了", "semantic"),
    ("用户下周二有一个重要的项目汇报，可能会很紧张", "foresight"),
    ("用户住在北京海淀区，已经住了三年了", "semantic"),
]

for content, layer in demos:
    r = requests.post(f"{API}/api/memory/add", json={"content": content, "user_id": USER, "layer": layer})
    result = r.json()
    status = "OK" if result.get("success") else result.get("message", "FAIL")
    print(f"  [{layer}] {status}: {content[:30]}...")
    time.sleep(0.3)

r = requests.post(f"{API}/api/graph/data", json={"user_id": USER, "limit": 200})
g = r.json()["data"]
layers = {}
elabels = {}
for n in g["nodes"]:
    layers[n["layer"]] = layers.get(n["layer"], 0) + 1
for e in g["edges"]:
    elabels[e["label"]] = elabels.get(e["label"], 0) + 1
print(f"\nGraph: {len(g['nodes'])} nodes, {len(g['edges'])} edges")
print(f"  Layers: {layers}")
print(f"  Edge labels: {elabels}")
