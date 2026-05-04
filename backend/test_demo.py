import requests
import time
import json

API = "http://localhost:8000"

messages = [
    "How are you today? I've been coding all day and I'm a bit tired.",
    "By the way, I love iced Americano, no sugar. Do you remember that?",
    "I'm preparing for my project presentation next week, feeling quite nervous about it.",
    "My cat Xiaoju has been keeping me company while I code. She's such a sweet orange tabby.",
    "I went for a 5km run this morning to clear my head. Trying to stay healthy despite the work pressure.",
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
    time.sleep(1)

# Wait for background tasks
print("\nWaiting for background note updates...")
time.sleep(15)

# Check context visualization
r = requests.post(f"{API}/api/chat/context-viz/demo", json={})
data = r.json()
if data.get("success"):
    d = data["data"]
    print(f"\n=== Context State ===")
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

# Check profile
r = requests.get(f"{API}/api/profile/demo")
data = r.json()
if data.get("success") and data.get("data"):
    p = data["data"]
    explicit = p.get("explicit_info", [])
    implicit = p.get("implicit_traits", [])
    print(f"\n=== Profile ===")
    print(f"Explicit info: {len(explicit)} items")
    for item in explicit[:5]:
        print(f"  [{item.get('category', '')}] {item.get('description', '')}")
    print(f"Implicit traits: {len(implicit)} items")
    for item in implicit[:3]:
        print(f"  [{item.get('category', '')}] {item.get('description', '')}")
