"""Local simulator entry gate, extracted from the Stage VI execution module.

The original router and all external venue integration are intentionally absent.
"""


def entry_permitted(state: dict | None) -> bool:
    # Preserve the Stage VI standalone simulator behavior.
    return state is None or (
        isinstance(state, dict)
        and state.get("mode") == "PAPER"
        and not state.get("kill_switch")
        and not state.get("reconciliation_freeze")
    )
