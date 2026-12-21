"""History node: the user's last 5 recharges, newest first. No LLM: plain formatting."""
from models import ConversationState, Reply
from nodes.common import Deps, arun


async def handle(state: ConversationState, deps: Deps) -> Reply:
    rows = await arun(deps.repo.recharge_history, state.user_id, 5)
    if not rows:
        return Reply(intent="history_check",
                     text="I could not find any recharge history for your account.")
    lines = [f"{i}. {row['recharge_date']:%d %b %Y} - ₹{row['amount']} - "
             f"{row['package_name']} - {row['status']} ({row['transaction_id']})"
             for i, row in enumerate(rows, 1)]
    return Reply(intent="history_check",
                 text="Your last recharges (newest first):\n" + "\n".join(lines))
