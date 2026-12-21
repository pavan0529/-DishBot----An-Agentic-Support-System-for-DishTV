"""Bonus: technical troubleshooting. An internal sub-route of general_chat (the six
intents are unchanged). Repeating the same issue escalates to support."""
from models import ConversationState, Reply
from nodes import rag, support
from nodes.common import Deps

STEPS_NOTE = "If this does not fix it, tell me and I will connect you to support."


async def handle(state: ConversationState, deps: Deps, issue_label: str | None) -> Reply:
    label = issue_label or "technical_issue"
    state.issue_counter = state.issue_counter + 1 if state.last_issue == label else 1
    state.last_issue = label
    if state.issue_counter >= deps.settings.issue_repeat_threshold:
        return support.escalate(state, "the same technical issue was reported again")
    reply = await rag.handle(state, deps, knowledge_bases=["dishtv"], intent="general_chat")
    if reply.source:
        reply.text = f"{reply.text}\n\n{STEPS_NOTE}"
    else:
        reply.text = ("I could not find troubleshooting steps for that. Please check the cable "
                      f"and power connections and restart the set-top box. {STEPS_NOTE}")
    return reply
