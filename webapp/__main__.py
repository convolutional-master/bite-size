import os

import uvicorn

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5028))
    print(f"Bite Size is at http://127.0.0.1:{port}")
    uvicorn.run("webapp.app:app", host="127.0.0.1", port=port, log_level="warning")
