import requests
import time
import json

API = "http://localhost:8000"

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

print("\nDemo data loaded!")

# Test chat
print("\n--- Testing chat ---")
t0 = time.time()
r = requests.post(f"{API}/api/chat", json={"message": "Hi, I'm Alex. I work as a backend developer.", "user_id": "demo"})
t1 = time.time()
data = r.json()
if data.get("success"):
    print(f"  Chat response ({t1-t0:.2f}s): {data['data']['message'][:100]}...")
    print(f"  Turn count: {data['data']['turn_count']}, Note patches: {data['data']['note_patches']}")
else:
    print(f"  Chat error: {data.get('error', 'unknown')}")

# Wait for background tasks
time.sleep(8)

# Check context visualization
r = requests.post(f"{API}/api/chat/context-viz/demo", json={})
data = r.json()
if data.get("success"):
    d = data["data"]
    print(f"\n--- Context State ---")
    print(f"  Stack frames: {len(d['stack'])}")
    print(f"  Heap sections: {list(d['heap']['sections'].keys())}")
    for sec_key, sec_data in d['heap']['sections'].items():
        print(f"    {sec_key}: {sec_data['count']} items -> {sec_data['items']}")
    print(f"  Turn counter: {d['turn_counter']}")
    print(f"  Total memories: {d.get('total_memories', 0)}")
