"""Opt-in bounded prompt warming for OpenAI-compatible chat endpoints."""
import contextvars
import threading
from collections.abc import Mapping

from hermes_sdk import CommandContext, HookContext, Plugin, SetupContext, middleware, turn
from hermes_sdk.middleware import MiddlewareContext, ModelRequest

from .warmer import Warmer, send

plugin = Plugin()
_lock = threading.RLock()
_active = {}


def _key(ctx):
    return str(ctx.services.profile_home)


def _warmer(ctx):
    with _lock:
        return _active[_key(ctx)]


def _plain(value):
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


@plugin.setup
def setup(ctx: SetupContext):
    scope = contextvars.copy_context()
    services = ctx.services
    key = str(services.profile_home)

    def transport(base_url, body, timeout):
        token = scope.run(services.secrets.get, "HERMES_SESSION_WARMER_API_KEY") or ""
        return send(base_url, body, timeout, token=token)

    warmer = Warmer(lambda: scope.run(services.settings.get, "warming", {}), transport=transport)
    with _lock:
        previous = _active.get(key)
        _active[key] = warmer
    if previous is not None:
        previous.command("stop")

    def cleanup():
        warmer.command("stop")
        with _lock:
            if _active.get(key) is warmer:
                del _active[key]

    return cleanup


@plugin.middleware(middleware.llm_request)
def capture(ctx: MiddlewareContext, event: ModelRequest):
    request = _plain(event.request)
    if event.has_private_fields and isinstance(request, dict):
        # Preserve the existing fail-closed behavior for unsupported request fields.
        request["__private_fields__"] = True
    return _warmer(ctx).capture(
        request=request, session_id=event.session_id or "", base_url=event.base_url or ""
    )


@plugin.on(turn.before_start)
def busy(ctx: HookContext, event):
    _warmer(ctx).busy(session_id=event.session_id or "")


@plugin.on(turn.reply_ready)
def idle(ctx: HookContext, event):
    _warmer(ctx).idle(session_id=event.session_id or "", assistant_response=event.assistant_response)


@plugin.on(turn.end)
def remove(ctx: HookContext, event):
    _warmer(ctx).remove(
        session_id=event.session_id or "",
        completed=bool(event.completed),
        failed=bool(event.failed),
        interrupted=bool(event.interrupted),
    )


@plugin.command(
    "warming",
    "Show session warmer status or stop it for this process",
    args_hint="[status|stop]",
)
def warming(ctx: CommandContext, raw_args: str):
    return _warmer(ctx).command(raw_args)
