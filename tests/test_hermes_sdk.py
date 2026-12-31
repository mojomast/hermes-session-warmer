import copy
import importlib.util
import json
import sys
from pathlib import Path

from hermes_sdk import turn
from hermes_sdk.middleware import MiddlewareContext, ModelRequest
from hermes_sdk.testing import FakeServices, TestHost

ROOT = Path(__file__).resolve().parents[1]


def load():
    name = "session_warmer_sdk_test"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_sdk_lifecycle_and_route_matching():
    module = load()
    assert not hasattr(module, "register")
    assert module.plugin.declarations()["provides_middleware"] == ["llm_request"]
    config = {"enabled": True, "base_url": "http://127.0.0.1:12345/v1", "models": ["test-model"]}
    services = FakeServices(settings={"warming": config}, session_id="s1")
    request = {"model": "test-model", "messages": [{"role": "user", "content": "hello"}]}
    with TestHost(module.plugin, services=services) as host:
        def capture(url, private=False):
            event = ModelRequest(
                request=copy.deepcopy(request), original_request=copy.deepcopy(request),
                session_id="s1", base_url=url, has_private_fields=private,
            )
            ctx = MiddlewareContext("hermes-session-warmer", None, services.to_services())
            return module.capture(ctx, event)

        host.fire_hook(turn.before_start, {
            "session_id": "s1", "user_message": "hello",
            "conversation_history": [], "is_first_turn": True,
        })
        assert capture(config["base_url"]) is None
        assert json.loads(host.run_command("warming", "status"))["sessions"] == 1
        capture(None)  # SDK does not expose remote model URLs; fail closed.
        assert json.loads(host.run_command("warming", "status"))["sessions"] == 0
        capture(config["base_url"], private=True)
        assert json.loads(host.run_command("warming", "status"))["sessions"] == 0
        capture(config["base_url"])
        host.fire_hook(turn.end, {"session_id": "s1", "completed": False})
        assert json.loads(host.run_command("warming", "status"))["sessions"] == 0
        assert json.loads(host.run_command("warming", "stop"))["stopped"] is True
