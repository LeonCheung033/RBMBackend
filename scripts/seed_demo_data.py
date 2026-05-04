import asyncio
import httpx
import json
import os
import sys

BASE_URL = os.getenv("BASE_URL", "http://localhost:8000")
USER_ID = "demo_user"

DEMO_DATA = [
    {"content": "用户说他喜欢喝冰美式咖啡，不加糖不加奶", "layer": "semantic", "metadata": {"category": "饮食偏好", "confidence": 0.95}},
    {"content": "用户的生日是1995年3月15日", "layer": "semantic", "metadata": {"category": "个人信息", "confidence": 1.0}},
    {"content": "用户最喜欢的编程语言是Python，主要做后端开发", "layer": "semantic", "metadata": {"category": "职业信息", "confidence": 0.9}},
    {"content": "用户对花粉过敏，春天需要特别注意", "layer": "semantic", "metadata": {"category": "健康信息", "confidence": 1.0}},
    {"content": "用户喜欢看科幻电影，最喜欢《星际穿越》和《银翼杀手2049》", "layer": "semantic", "metadata": {"category": "娱乐偏好", "confidence": 0.85}},
    {"content": "用户养了一只橘猫叫小橘，已经养了3年", "layer": "semantic", "metadata": {"category": "宠物信息", "confidence": 0.95}},
    {"content": "用户喜欢蓝色和深绿色", "layer": "semantic", "metadata": {"category": "颜色偏好", "confidence": 0.8}},
    {"content": "用户是素食主义者，但偶尔吃鱼", "layer": "semantic", "metadata": {"category": "饮食偏好", "confidence": 0.9}},
    {"content": "用户最近在学吉他，每天晚上练习30分钟", "layer": "episodic", "metadata": {"category": "近期活动", "timestamp": "2026-04-15"}},
    {"content": "用户今天心情不太好，说工作压力比较大", "layer": "episodic", "metadata": {"category": "情绪状态", "timestamp": "2026-04-18"}},
    {"content": "用户昨天跑了5公里，说想坚持跑步减肥", "layer": "episodic", "metadata": {"category": "运动健身", "timestamp": "2026-04-17"}},
    {"content": "用户上周去了日本京都旅行，拍了很多照片", "layer": "episodic", "metadata": {"category": "旅行经历", "timestamp": "2026-04-12"}},
    {"content": "用户今天提到要准备下周的项目汇报，有点紧张", "layer": "episodic", "metadata": {"category": "工作动态", "timestamp": "2026-04-18"}},
    {"content": "用户中午吃了一家新开的日料店，觉得味道不错", "layer": "episodic", "metadata": {"category": "饮食体验", "timestamp": "2026-04-16"}},
    {"content": "用户分享了一张他养的橘猫的照片，小橘在阳台上晒太阳", "layer": "multimodal", "metadata": {"category": "宠物照片", "has_attachment": True, "filename": "xiaoju_sunbathing.jpg"}},
    {"content": "用户发了一张旅行照片，是在日本京都的金阁寺拍的", "layer": "multimodal", "metadata": {"category": "旅行照片", "has_attachment": True, "filename": "kyoto_kinkakuji.jpg"}},
    {"content": "用户分享了一张吉他练习的视频截图", "layer": "multimodal", "metadata": {"category": "学习记录", "has_attachment": True, "filename": "guitar_practice.png"}},
]

LONGMEMEVAL_STYLE_DATA = [
    {"content": "用户说他以前在百度工作过两年，后来跳槽到了字节跳动", "layer": "semantic", "metadata": {"category": "工作经历", "confidence": 0.9}},
    {"content": "用户说他妈妈是老师，爸爸是医生", "layer": "semantic", "metadata": {"category": "家庭信息", "confidence": 0.85}},
    {"content": "用户上周说不喜欢吃辣，但这个月又说想尝试川菜", "layer": "episodic", "metadata": {"category": "饮食变化", "timestamp": "2026-04-10", "conflict_with": "饮食偏好"}},
    {"content": "用户三个月前说他在用MacBook Pro，上周换了ThinkPad", "layer": "episodic", "metadata": {"category": "设备变更", "timestamp": "2026-01-18", "knowledge_update": True}},
    {"content": "用户去年住在朝阳区，今年搬到了海淀区", "layer": "episodic", "metadata": {"category": "住址变更", "timestamp": "2026-02-01", "knowledge_update": True}},
]


async def seed_data(data_set="demo", clear_first=True):
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=120) as client:
        if clear_first:
            print("🗑️  Clearing existing memories...")
            r = await client.get(f"/api/memory/all/{USER_ID}")
            if r.json().get("success"):
                for m in r.json()["data"]:
                    await client.delete(f"/api/memory/{m['id']}")
            print("✅ Cleared")

        dataset = DEMO_DATA if data_set == "demo" else LONGMEMEVAL_STYLE_DATA
        if data_set == "all":
            dataset = DEMO_DATA + LONGMEMEVAL_STYLE_DATA

        print(f"\n📦 Seeding {len(dataset)} memories ({data_set} dataset)...")
        success_count = 0
        for i, item in enumerate(dataset):
            try:
                r = await client.post("/api/memory/add", json={
                    "content": item["content"],
                    "user_id": USER_ID,
                    "layer": item["layer"],
                    "metadata": item.get("metadata"),
                })
                if r.json().get("success"):
                    success_count += 1
                    layer_icon = {"episodic": "🔴", "semantic": "🟢", "multimodal": "🟡"}[item["layer"]]
                    print(f"  {layer_icon} [{i+1}/{len(dataset)}] {item['content'][:50]}...")
                else:
                    print(f"  ❌ [{i+1}/{len(dataset)}] Failed: {item['content'][:30]}")
                await asyncio.sleep(1.0)
            except Exception as e:
                print(f"  ❌ [{i+1}/{len(dataset)}] Error: {e}")

        r = await client.get(f"/api/stats/{USER_ID}")
        stats = r.json().get("data", {})

        print(f"\n✅ Seeded {success_count}/{len(dataset)} memories")
        print(f"📊 Stats: Total={stats.get('total', 0)}, "
              f"Episodic={stats.get('by_layer', {}).get('episodic', 0)}, "
              f"Semantic={stats.get('by_layer', {}).get('semantic', 0)}, "
              f"Multimodal={stats.get('by_layer', {}).get('multimodal', 0)}")


async def verify_recall():
    print("\n🔍 Verifying recall accuracy...")
    test_queries = [
        ("用户喜欢喝什么", ["冰美式", "咖啡"]),
        ("用户生日是什么时候", ["3月15", "1995"]),
        ("用户养了什么宠物", ["橘猫", "小橘"]),
        ("用户对什么过敏", ["花粉"]),
        ("用户最近在学什么", ["吉他"]),
        ("用户去了哪里旅行", ["日本", "京都"]),
        ("用户的工作是什么", ["后端", "Python"]),
        ("用户有什么饮食限制", ["素食", "鱼"]),
    ]

    async with httpx.AsyncClient(base_url=BASE_URL, timeout=120) as client:
        correct = 0
        for query, expected in test_queries:
            r = await client.post("/api/memory/search", json={
                "query": query, "user_id": USER_ID, "limit": 3
            })
            results_text = json.dumps(r.json().get("data", []), ensure_ascii=False)
            hit = any(kw in results_text for kw in expected)
            status = "✅" if hit else "❌"
            correct += hit
            print(f"  {status} '{query}' → expected {expected}")

        total = len(test_queries)
        print(f"\n📊 Recall accuracy: {correct}/{total} ({correct/total:.0%})")


if __name__ == "__main__":
    data_set = sys.argv[1] if len(sys.argv) > 1 else "all"
    asyncio.run(seed_data(data_set))
    asyncio.run(verify_recall())
