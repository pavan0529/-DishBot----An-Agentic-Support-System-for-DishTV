from app.core.config import Settings
from app.database.connection import CHATS


async def test_state_is_stored_in_mongodb_and_survives_restart(bot, repo):
    await bot("Tell me about the Dish SMRT Hub")
    doc = repo.db[CHATS].find_one({"kind": "state"})
    assert doc["_id"] == "state::user_001::c1"
    state = repo.load_state("user_001", "c1")
    assert state.last_product == "Dish SMRT Hub" and state.current_intent == "product_inquiry"
    assert [t.role for t in state.conversation_history] == ["user", "assistant"]
    result = await bot("what is its price?")  # `bot` builds a brand-new workflow each call
    assert result["intent"] == "product_inquiry"


async def test_every_interaction_is_logged(bot, repo):
    await bot("Hello there")
    await bot("show my recharge history")
    turns = list(repo.db[CHATS].find({"kind": "turn"}))
    assert len(turns) == 2 and {"conversation_id", "user_id", "user_message",
                                "assistant_response", "timestamp"} <= set(turns[0])


async def test_conversations_and_users_are_isolated(bot, repo):
    await bot("Tell me about the Dish SMRT Hub", user="u1", conv="a")
    other_conversation = await bot("what is its price?", user="u1", conv="b")
    other_user = await bot("what is its price?", user="u2", conv="a")
    assert "Which product" in other_conversation["response"]
    assert "Which product" in other_user["response"]


async def test_history_in_state_is_bounded(bot, repo, settings):
    for _ in range(settings.history_turns + 4):
        await bot("Hello there")
    state = repo.load_state("user_001", "c1")
    assert len(state.conversation_history) == 2 * settings.history_turns


async def test_default_threshold_is_configurable():
    assert Settings(_env_file=None).issue_repeat_threshold == 2
    assert Settings(_env_file=None, issue_repeat_threshold=3).issue_repeat_threshold == 3
