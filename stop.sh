#!/bin/bash
echo "🛑 Stopping C2 Memory Module..."
PID=$(lsof -ti:8000 2>/dev/null)
if [ -n "$PID" ]; then
    kill $PID 2>/dev/null
    echo "✅ Stopped process $PID on port 8000"
else
    echo "ℹ️  No process found on port 8000"
fi
