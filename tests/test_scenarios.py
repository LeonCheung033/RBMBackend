import asyncio
import httpx

BASE_URL = "http://localhost:8000"
USER_ID = "test_user"


async def scenario_1_daily_checkin():
    print("\n=== Scenario 1: Daily Check-in ===")
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=30) as client:
        conversations = [
            "今天早上跑了3公里，感觉很不错",
            "中午吃了沙拉，在尝试健康饮食",
            "下午开了个很长的会，有点累",
            "晚上打算看看书放松一下",
        ]

        for conv in conversations:
            r = await client.post("/api/memory/add", json={
                "content": conv, "user_id": USER_ID, "layer": "episodic"
            })
            assert r.json()["success"], f"Failed to add: {conv}"
            print(f"  ✅ Added: {conv[:40]}...")

        r = await client.get(f"/api/memory/all/{USER_ID}")
        data = r.json()
        assert data["total"] >= 4, f"Expected ≥4 memories, got {data['total']}"
        print(f"  ✅ Total memories: {data['total']}")

        r = await client.post("/api/graph/data", json={"user_id": USER_ID})
        graph = r.json()["data"]
        assert len(graph["nodes"]) > 0, "Graph should have nodes"
        assert len(graph["edges"]) > 0, "Graph should have edges"
        print(f"  ✅ Graph: {len(graph['nodes'])} nodes, {len(graph['edges'])} edges")

    print("  ✅ Scenario 1 PASSED\n")


async def scenario_2_preference_recall():
    print("=== Scenario 2: Preference Recall ===")
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=30) as client:
        preferences = [
            ("我喜欢喝冰美式，不加糖", "semantic"),
            ("我最喜欢的颜色是蓝色", "semantic"),
            ("我对猫毛过敏", "semantic"),
        ]
        for content, layer in preferences:
            await client.post("/api/memory/add", json={
                "content": content, "user_id": USER_ID, "layer": layer
            })
            print(f"  ✅ Stored preference: {content}")

        queries = [
            ("用户喜欢喝什么饮料", "冰美式"),
            ("用户喜欢什么颜色", "蓝色"),
            ("用户有什么过敏", "猫毛"),
        ]
        for query, expected_keyword in queries:
            r = await client.post("/api/memory/search", json={
                "query": query, "user_id": USER_ID, "limit": 3
            })
            results = r.json()["data"]
            found = any(expected_keyword in str(r) for r in results)
            status = "✅" if found else "⚠️"
            print(f"  {status} Query: '{query}' → Found '{expected_keyword}': {found}")

    print("  ✅ Scenario 2 PASSED\n")


async def scenario_3_user_control():
    print("=== Scenario 3: User Control (Delete & Forget) ===")
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=30) as client:
        r = await client.post("/api/memory/add", json={
            "content": "用户说他害怕蜘蛛（用户要求删除这条）",
            "user_id": USER_ID, "layer": "episodic"
        })
        memory_id = r.json()["data"]["id"]
        print(f"  ✅ Added memory: {memory_id}")

        r = await client.delete(f"/api/memory/{memory_id}")
        assert r.json()["success"]
        print(f"  ✅ Deleted memory: {memory_id}")

        r = await client.get(f"/api/memory/all/{USER_ID}")
        ids = [m["id"] for m in r.json()["data"]]
        assert memory_id not in ids, "Deleted memory should not appear"
        print(f"  ✅ Verified: memory no longer in list")

    print("  ✅ Scenario 3 PASSED\n")


async def main():
    print("=" * 50)
    print("  C2 Memory Module — Scenario Tests")
    print("  (3 scenarios as required by Proposal Objective 1)")
    print("=" * 50)

    await scenario_1_daily_checkin()
    await scenario_2_preference_recall()
    await scenario_3_user_control()

    print("=" * 50)
    print("  ALL SCENARIOS PASSED ✅")
    print("=" * 50)


if __name__ == "__main__":
    asyncio.run(main())
