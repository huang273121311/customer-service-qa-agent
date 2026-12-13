"""Run local setup checks for Step 0."""

import argparse
from importlib import import_module

from pydantic import ValidationError

from .llm_client import LLMClient
from .schemas import Conversation, SemanticAssessment
from .settings import ModelSettings, list_configured_profiles, load_model_settings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-config", action="store_true", help="Validate local model settings")
    parser.add_argument("--profile", default="default", help="Model profile to validate (e.g. default, qwen)")
    args = parser.parse_args()

    for module in ("fastapi", "httpx", "uvicorn"):
        import_module(module)

    Conversation.model_validate({
        "conversation_id": "smoke",
        "turns": [{"turn_id": "smoke:1", "speaker": "customer", "text": "请问怎么退货？"}],
    })
    SemanticAssessment.model_validate({"confidence": 0.95, "findings": []})

    # Verify LLMClient can be instantiated with local smoke settings (no network call)
    smoke_settings = ModelSettings(
        base_url="https://api.deepseek.com/v1",
        model_name="deepseek-chat",
        api_key="sk-smoke-placeholder",
    )
    smoke_client = LLMClient(smoke_settings)
    assert smoke_client.max_concurrency == 5
    print("Step 0: dependencies, schemas, and LLMClient OK")

    if args.check_config:
        try:
            settings = load_model_settings(profile=args.profile)
        except ValidationError as error:
            fields = ", ".join(str(issue["loc"][0]) for issue in error.errors(include_input=False))
            parser.exit(1, f"Missing or invalid model settings ({args.profile}): {fields}\n")
        profiles = list_configured_profiles()
        print(
            f"Step 0: model profile '{settings.profile}' OK "
            f"(model={settings.model_name}, concurrency={settings.max_concurrency}, "
            f"retries={settings.max_retries}, configured_profiles={profiles})"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
