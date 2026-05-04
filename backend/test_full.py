import requests
import time
import json

API = "http://localhost:8000"

print("=== Step 1: Load demo memories ===")
demos = [
    {"content": "User mentioned learning guitar, practicing 30 mins every evening", "layer": "episodic"},
    {"content": "User likes iced Americano coffee, no sugar", "layer": "semantic"},
    {"content": "User shared a photo of their cat, an orange tabby named Xiaoju", "layer": "multimodal"},
    {"content": "User felt down today, mentioned high work pressure", "layer": "episodic"},
    {"content": "User birthday is March 15th", "layer": "semantic"},
    {"content": "User loves sci-fi movies, favorite is Interstellar", "layer": "semantic"},
    {"content": "User ran 5km yesterday, wants to keep running to lose weight", "layer": "episodic"},
    {"content": "User posted a travel photo taken in Kyoto, Japan", "layer": "multimodal"},
    {"content": "User is a backend developer, mainly using Python and Go", "layer": "semantic"},
    {"content": "User mentioned preparing for next week project presentation, feeling nervous", "layer": "episodic"},
]

for d in demos:
    r = requests.post(f"{API}/api/memory/add", json={"content": d["content"], "user_id": "demo", "layer": d["layer"]})
    print(f"  Added: {d['content'][:40]}... -> {r.json().get('success', False)}")
    time.sleep(0.3)

print("\n=== Step 2: Send chat messages ===")
messages = [
    "Hi, I'm Alex. I work as a backend developer.",
    "How are you today? I've been coding all day and I'm a bit tired.",
    "By the way, I love iced Americano, no sugar. Do you remember that?",
    "I'm preparing for my project presentation next week, feeling quite nervous about it.",
    "My cat Xiaoju has been keeping me company while I code. She's such a sweet orange tabby.",
    "I went for a 5km run this morning to clear my head. Trying to stay healthy despite the work pressure.",
    "My birthday is coming up on March 15th. Any suggestions for what I should do?",
]

for msg in messages:
    t0 = time.time()
    r = requests.post(f"{API}/api/chat", json={"message": msg, "user_id": "demo"})
    t1 = time.time()
    data = r.json()
    if data.get("success"):
        print(f"  [{t1-t0:.1f}s] User: {msg[:50]}...")
        print(f"         Bot: {data['data']['message'][:80]}...")
    else:
        print(f"  Error: {data.get('error', 'unknown')}")

print("\nWaiting for background tasks...")
time.sleep(20)

print("\n=== Step 3: Check context visualization ===")
r = requests.get(f"{API}/api/chat/context-viz/demo")
data = r.json()
if data.get("success"):
    d = data["data"]
    print(f"Stack frames: {len(d['stack'])}")
    for f in d['stack']:
        print(f"  Frame: {f['topic']} | {f['message_count']} msgs | current={f['is_current']}")
    print(f"\nHeap sections:")
    for sec_key, sec_data in d['heap']['sections'].items():
        items = sec_data.get('items', [])
        if items:
            print(f"  {sec_data['name']} ({sec_data['count']}): {items}")
        else:
            print(f"  {sec_data['name']}: (empty)")
    print(f"\nTurn counter: {d['turn_counter']}")
    print(f"Total memories: {d.get('total_memories', 0)}")

print("\n=== Step 4: Check profile ===")
r = requests.get(f"{API}/api/profile/demo")
data = r.json()
if data.get("success") and data.get("data"):
    p = data["data"]
    explicit = p.get("explicit_info", [])
    implicit = p.get("implicit_traits", [])
    print(f"Explicit info: {len(explicit)} items")
    for item in explicit[:8]:
        print(f"  [{item.get('category', '')}] {item.get('description', '')}")
    print(f"Implicit traits: {len(implicit)} items")
    for item in implicit[:3]:
        print(f"  [{item.get('category', '')}] {item.get('description', '')}")

print("\n=== Step 5: Check graph data ===")
r = requests.post(f"{API}/api/graph/data", json={"user_id": "demo", "limit": 20})
data = r.json()
if data.get("success"):
    d = data.get("data", {})
    nodes = d.get("nodes", [])
    edges = d.get("edges", [])
    print(f"Graph: {len(nodes)} nodes, {len(edges)} edges")
    for n in nodes[:8]:
        label = n.get("label", n.get("id", ""))
        ntype = n.get("type", "")
        print(f"  Node: {label} ({ntype})")
    for e in edges[:8]:
        print(f"  Edge: {e.get('source','')} -> {e.get('target','')} [{e.get('label','')}]")
else:
    print(f"Graph error: {data}")

print("\n=== Step 6: Check stats ===")
r = requests.get(f"{API}/api/stats/demo")
data = r.json()
if data.get("success"):
    print(f"Stats: {json.dumps(data['data'], indent=2)[:300]}")
