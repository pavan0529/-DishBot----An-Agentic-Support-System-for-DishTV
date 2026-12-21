"""Support Escalation node. SIMULATED: no real agent or ticket system exists.

Triggers: the user asks for a human, clearly negative sentiment, or the same technical
issue repeated (state.issue_counter reached ISSUE_REPEAT_THRESHOLD).
"""
from uuid import uuid4

from models import ConversationState, Reply
from nodes.common import Deps


def escalate(state: ConversationState, reason: str) -> Reply:
    if not state.ticket_id:  # one ticket per conversation, so repeats do not spam tickets
        state.ticket_id = f"TKT-{uuid4().hex[:8].upper()}"
    state.issue_counter = 0
    state.last_issue = None
    state.active_task = None
    return Reply(
        intent="escalate_support",
        text=f"I am connecting you with a live agent. Your ticket ID is #{state.ticket_id}.\n"
             f"(Demo only: no real agent is connected. Reason: {reason}.)")


async def handle(state: ConversationState, deps: Deps, reason: str = "user request") -> Reply:
    return escalate(state, reason)
