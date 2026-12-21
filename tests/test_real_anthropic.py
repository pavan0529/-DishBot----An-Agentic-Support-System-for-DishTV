"""Real Claude checks. Skipped unless you opt in (they cost a little money):
    $env:RUN_ANTHROPIC_TESTS="1"; uv run pytest tests/test_real_anthropic.py -v
Run them only after the organisation approved sending the knowledge base to Anthropic."""
import os

import pytest

pytestmark = [pytest.mark.live,
              pytest.mark.skipif(os.getenv("RUN_ANTHROPIC_TESTS") != "1",
                                 reason="set RUN_ANTHROPIC_TESTS=1 to call the real Anthropic API")]


def test_key_has_generation_and_local_embedding_access():
    import model_provider
    assert model_provider.check() == 0


async def test_real_supervisor_routes_six_intents():
    from config import get_settings
    from models import ConversationState
    from model_provider import get_llm
    from nodes.common import Deps
    from nodes.supervisor import classify
    cases = {"What features does Dish SMRT Hub have?": "product_inquiry",
             "What services does TechChefz offer?": "company_info",
             "Recharge my account for ₹500": "recharge_request",
             "When did I last recharge?": "history_check",
             "I want to talk to a human": "escalate_support", "Hello": "general_chat"}
    deps = Deps(settings=get_settings(), llm=get_llm(), repo=None, retriever=None)
    for message, expected in cases.items():
        state = ConversationState(user_id="u", conversation_id="c", latest_message=message)
        result, _ = await classify(state, deps)
        assert result.intent == expected, message


async def test_real_claude_structured_recharge_extraction():
    from model_provider import get_llm, ask_structured
    from models import RechargeExtraction
    from nodes.recharge import EXTRACT
    llm = get_llm()
    assert llm.metadata.is_function_calling_model
    result = await ask_structured(llm, RechargeExtraction, EXTRACT,
                                  message="Recharge 500 rupees on Gold", amount=None, package=None)
    assert result.amount == 500 and result.package_name and "gold" in result.package_name.lower()
