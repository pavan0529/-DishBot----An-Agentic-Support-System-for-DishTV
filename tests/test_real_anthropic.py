"""Real Claude checks. Skipped unless you opt in (they cost a little money):
    $env:RUN_ANTHROPIC_TESTS="1"; uv run pytest tests/test_real_anthropic.py -v
Run them only after the organisation approved sending the knowledge base to Anthropic."""
import os

import pytest

pytestmark = [pytest.mark.live,
              pytest.mark.skipif(os.getenv("RUN_ANTHROPIC_TESTS") != "1",
                                 reason="set RUN_ANTHROPIC_TESTS=1 to call the real Anthropic API")]


def test_key_has_generation_and_local_embedding_access():
    import app.core.model_provider as model_provider
    assert model_provider.check() == 0


async def test_real_supervisor_routes_six_intents():
    from app.core.config import get_settings
    from app.schemas.models import ConversationState
    from app.core.model_provider import get_llm
    from app.agents.nodes import Deps
    from app.agents.nodes import classify_intent
    cases = {"What features does Dish SMRT Hub have?": "product_inquiry",
             "What services does TechChefz offer?": "company_info",
             "Recharge my account for ₹500": "recharge_request",
             "When did I last recharge?": "history_check",
             "I want to talk to a human": "escalate_support", "Hello": "general_chat"}
    deps = Deps(settings=get_settings(), llm=get_llm(), repo=None, retriever=None)
    for message, expected in cases.items():
        state = ConversationState(user_id="u", conversation_id="c", latest_message=message)
        result, _ = await classify_intent(state, deps)
        assert result.intent == expected, message


async def test_real_claude_structured_recharge_extraction():
    from app.core.model_provider import get_llm, ask_structured
    from app.schemas.models import RechargeExtraction
    from app.agents.nodes import RECHARGE_EXTRACT
    llm = get_llm()
    assert llm.metadata.is_function_calling_model
    result = await ask_structured(llm, RechargeExtraction, RECHARGE_EXTRACT,
                                  message="Recharge 500 rupees on Gold", amount=None, package=None)
    assert result.amount == 500 and result.package_name and "gold" in result.package_name.lower()
