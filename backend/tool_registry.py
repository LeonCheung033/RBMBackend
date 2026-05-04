import json
from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass, field


@dataclass
class ToolDefinition:
    name: str
    description: str
    schema: Dict[str, Any]
    handler: Optional[Callable] = None
    check_fn: Optional[Callable] = None
    category: str = "general"
    dangerous: bool = False


class ToolRegistry:
    _tools: Dict[str, ToolDefinition] = {}

    @classmethod
    def register(
        cls,
        name: str,
        description: str,
        schema: Dict[str, Any],
        handler: Optional[Callable] = None,
        check_fn: Optional[Callable] = None,
        category: str = "general",
        dangerous: bool = False,
    ):
        cls._tools[name] = ToolDefinition(
            name=name,
            description=description,
            schema=schema,
            handler=handler,
            check_fn=check_fn,
            category=category,
            dangerous=dangerous,
        )

    @classmethod
    def unregister(cls, name: str):
        cls._tools.pop(name, None)

    @classmethod
    def get(cls, name: str) -> Optional[ToolDefinition]:
        return cls._tools.get(name)

    @classmethod
    def get_available_tools(cls, user_id: str = "default_user") -> List[ToolDefinition]:
        return [
            t for t in cls._tools.values()
            if t.check_fn is None or t.check_fn(user_id)
        ]

    @classmethod
    def get_schemas(cls, user_id: str = "default_user") -> List[Dict[str, Any]]:
        return [t.schema for t in cls.get_available_tools(user_id)]

    @classmethod
    async def execute(cls, name: str, args: Dict[str, Any], user_id: str = "default_user") -> str:
        tool = cls._tools.get(name)
        if not tool:
            return json.dumps({"success": False, "error": f"Unknown tool: {name}"})
        if tool.check_fn and not tool.check_fn(user_id):
            return json.dumps({"success": False, "error": f"Tool '{name}' not available for user {user_id}"})
        if not tool.handler:
            return json.dumps({"success": False, "error": f"No handler for tool: {name}"})
        try:
            result = tool.handler(args, user_id)
            if isinstance(result, str):
                return result
            return json.dumps(result, ensure_ascii=False)
        except Exception as e:
            return json.dumps({"success": False, "error": str(e)})

    @classmethod
    def list_tools(cls) -> List[Dict[str, Any]]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "category": t.category,
                "dangerous": t.dangerous,
            }
            for t in cls._tools.values()
        ]
