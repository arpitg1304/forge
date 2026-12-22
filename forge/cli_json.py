"""One JSON result per CLI invocation, including parsing and runtime errors."""

from __future__ import annotations

import json
import math
import sys
from contextlib import redirect_stdout
from contextvars import ContextVar
from copy import copy
from dataclasses import asdict, is_dataclass
from io import StringIO
from typing import Any

from typer import Abort
from typer.core import TyperGroup

try:
    from typer._click.exceptions import ClickException
except ImportError:  # Typer versions using the external Click package
    from click import ClickException

_response: ContextVar[dict | None] = ContextVar("forge_response", default=None)


def json_mode() -> bool:
    return _response.get() is not None


def publish(value: Any) -> None:
    """Register a structured result without changing normal terminal output."""
    response = _response.get()
    if response is not None:
        response["data"] = value


def _clean(value):
    if hasattr(value, "to_dict"):
        value = value.to_dict()
    elif is_dataclass(value):
        value = asdict(value)
    elif hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _add_to_children(command, option):
    for child in getattr(command, "commands", {}).values():
        child.params.append(copy(option))
        _add_to_children(child, option)


class ForgeGroup(TyperGroup):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Let Typer build the flag using its public Option API. Nested commands
        # only need to accept the flag, never pass it to their callbacks.
        option = copy(next(p for p in self.params if "--json" in p.opts))
        option.expose_value = False
        _add_to_children(self, option)

    def main(self, args=None, prog_name=None, **kwargs):
        argv = list(sys.argv[1:] if args is None else args)
        options = argv[: argv.index("--")] if "--" in argv else argv
        if "--json" not in options:
            return super().main(args=args, prog_name=prog_name, **kwargs)

        standalone = kwargs.pop("standalone_mode", True)
        response = {"data": None}
        token = _response.set(response)
        log = StringIO()
        code = 0
        error = None
        try:
            with redirect_stdout(log):
                result = super().main(
                    args=argv, prog_name=prog_name, standalone_mode=False, **kwargs
                )
                if isinstance(result, int):
                    code = result
        except ClickException as exc:
            code, error = exc.exit_code, exc.format_message()
        except (Abort, KeyboardInterrupt):
            code, error = 130, "Interrupted"
        except Exception as exc:
            code, error = 1, str(exc) or type(exc).__name__
        finally:
            _response.reset(token)
        if code and not error:
            error = log.getvalue().strip() or "Command failed"
        if not code and response["data"] is None:
            response["data"] = {"message": log.getvalue().strip()}
        response.update(ok=code == 0, exit_code=code, error=error)
        print(json.dumps(_clean(response), allow_nan=False, default=str))
        if standalone:
            raise SystemExit(code)
        return code
