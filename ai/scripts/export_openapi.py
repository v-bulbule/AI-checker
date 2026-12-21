"""Write the OpenAPI schema: python scripts/export_openapi.py docs/openapi.json"""
import json
import sys

from ai_api.main import create_app
from ai_api.settings import ApiSettings

app = create_app(ApiSettings(env="development", docs_enabled=True, log_json=False))
with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump(app.openapi(), f, indent=2, sort_keys=True)
    f.write("\n")
