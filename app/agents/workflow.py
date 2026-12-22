"""The DishBot LlamaIndex Workflow (Supervisor-Worker / hub-and-spoke).

StartEvent -> load_state -> RouteEvent -> supervise -> <Intent>Event -> worker -> ReplyEvent
           -> persist -> StopEvent

The conversation state lives in the workflow Context while the request runs and is
checkpointed to MongoDB at the end (and loaded again at the start of the next request).
"""
import asyncio

from llama_index.core.workflow import Context, Event, StartEvent, StopEvent, Workflow, step

from app.schemas.models import ConversationState, Reply, Turn
from app.agents import nodes
from app.agents.nodes import Deps, arun
from app.core.usage import current_worker, install, start_request

MAX_LOCKS = 2000


def _request_usage() -> dict:
    from app.core.usage import _request
    usage = _request.get() or {"calls": [], "cost_usd": 0.0}
    return {"llm_calls": sum(c["kind"] == "llm" for c in usage["calls"]),
            "input_tokens": sum(c.get("input", 0) for c in usage["calls"]),
            "cached_tokens": sum(c.get("cached", 0) for c in usage["calls"]),
            "output_tokens": sum(c.get("output", 0) for c in usage["calls"]),
            "cache_creation_input_tokens": sum(c.get("cache_creation", 0) for c in usage["calls"]),
            "embedding_tokens_estimated": sum(c.get("embedding_tokens", 0) for c in usage["calls"]),
            "by_worker": sorted({c["worker"] for c in usage["calls"]}),
            "estimated_cost_usd": round(usage["cost_usd"], 8)}


class RouteEvent(Event):
    pass


class ProductEvent(Event):
    pass


class CompanyEvent(Event):
    knowledge_bases: list[str] = ["techchefz"]
    intent: str = "company_info"


class RechargeEvent(Event):
    pass


class HistoryEvent(Event):
    pass


class SupportEvent(Event):
    reason: str = "user request"


class GeneralEvent(Event):
    pass


class TroubleshootEvent(Event):
    issue_label: str | None = None


class ReplyEvent(Event):
    reply: Reply


class DishBotWorkflow(Workflow):
    def __init__(self, deps: Deps, **kwargs):
        kwargs.setdefault("timeout", deps.settings.workflow_timeout)
        super().__init__(**kwargs)
        self.deps = deps
        self._locks: dict[tuple[str, str], asyncio.Lock] = {}

    # ---------- entry point used by the API ----------
    async def chat(self, *, user_id: str, conversation_id: str, message: str) -> dict:
        """One request at a time per conversation, so a double-click cannot run twice."""
        if len(self._locks) > MAX_LOCKS:
            self._locks = {k: v for k, v in self._locks.items() if v.locked()}
        lock = self._locks.setdefault((user_id, conversation_id), asyncio.Lock())
        async with lock:
            install()
            start_request()
            return await self.run(user_id=user_id, conversation_id=conversation_id,
                                  message=message)

    # ---------- steps ----------
    @step
    async def load_state(self, ctx: Context, ev: StartEvent) -> RouteEvent:
        user_id, conversation_id = ev.user_id, ev.conversation_id
        state = await arun(self.deps.repo.load_state, user_id, conversation_id)
        state = state or ConversationState(user_id=user_id, conversation_id=conversation_id)
        state.latest_message = ev.message
        await ctx.store.set("state", state)
        await ctx.store.set("note", "")
        return RouteEvent()

    @step
    async def supervise(
        self, ctx: Context, ev: RouteEvent
    ) -> (ProductEvent | CompanyEvent | RechargeEvent | HistoryEvent | SupportEvent
          | GeneralEvent | TroubleshootEvent):
        current_worker.set("supervisor")
        state: ConversationState = await ctx.store.get("state")
        result, route = await nodes.classify_intent(state, self.deps)
        state.current_intent = result.intent
        state.sentiment = result.sentiment
        if route != "recharge_request" and state.pending_recharge_details:
            # The user moved on: an unconfirmed recharge must not stay armed.
            state.pending_recharge_details = None
            state.awaiting_confirmation = False
            state.active_task = None
            await ctx.store.set("note", "\n\n(Your pending recharge was cancelled. "
                                        "Nothing was charged.)")
        if route not in ("troubleshooting",) and result.topic != "technical_issue":
            if route != "escalate_support":
                state.issue_counter = 0
                state.last_issue = None
        if route == "product_inquiry":
            return ProductEvent()
        if route == "company_info":
            return CompanyEvent()
        if route == "dishtv_help":  # internal sub-route of general_chat: DishTV FAQ search
            return CompanyEvent(knowledge_bases=["dishtv"], intent="general_chat")
        if route == "recharge_request":
            return RechargeEvent()
        if route == "history_check":
            return HistoryEvent()
        if route == "escalate_support":
            reason = ("negative sentiment" if result.sentiment == "negative"
                      else "you asked for a human agent")
            return SupportEvent(reason=reason)
        if route == "troubleshooting":
            return TroubleshootEvent(issue_label=result.issue_label)
        return GeneralEvent()

    @step
    async def product_node(self, ctx: Context, ev: ProductEvent) -> ReplyEvent:
        current_worker.set("products")
        return ReplyEvent(reply=await nodes.handle_products(await ctx.store.get("state"), self.deps))

    @step
    async def company_node(self, ctx: Context, ev: CompanyEvent) -> ReplyEvent:
        current_worker.set("rag")
        return ReplyEvent(reply=await nodes.handle_rag(
            await ctx.store.get("state"), self.deps, ev.knowledge_bases, ev.intent))

    @step
    async def recharge_node(self, ctx: Context, ev: RechargeEvent) -> ReplyEvent:
        current_worker.set("recharge")
        return ReplyEvent(reply=await nodes.handle_recharge(await ctx.store.get("state"), self.deps))

    @step
    async def history_node(self, ctx: Context, ev: HistoryEvent) -> ReplyEvent:
        current_worker.set("history")
        return ReplyEvent(reply=await nodes.handle_history(await ctx.store.get("state"), self.deps))

    @step
    async def support_node(self, ctx: Context, ev: SupportEvent) -> ReplyEvent:
        current_worker.set("support")
        return ReplyEvent(reply=await nodes.handle_support(
            await ctx.store.get("state"), self.deps, ev.reason))

    @step
    async def general_node(self, ctx: Context, ev: GeneralEvent) -> ReplyEvent:
        current_worker.set("general")
        return ReplyEvent(reply=await nodes.handle_general(await ctx.store.get("state"), self.deps))

    @step
    async def troubleshoot_node(self, ctx: Context, ev: TroubleshootEvent) -> ReplyEvent:
        current_worker.set("troubleshoot")
        return ReplyEvent(reply=await nodes.handle_troubleshoot(
            await ctx.store.get("state"), self.deps, ev.issue_label))

    @step
    async def persist(self, ctx: Context, ev: ReplyEvent) -> StopEvent:
        state: ConversationState = await ctx.store.get("state")
        reply = ev.reply
        text = reply.text + await ctx.store.get("note")
        state.conversation_history += [Turn(role="user", content=state.latest_message),
                                       Turn(role="assistant", content=text)]
        state.conversation_history = state.conversation_history[-2 * self.deps.settings.history_turns:]
        await arun(self.deps.repo.save_state, state)
        used = _request_usage()
        await arun(self.deps.repo.log_turn, state=state, user_message=state.latest_message,
                   response=text, intent=reply.intent, source=reply.source, usage=used)
        return StopEvent(result={"response": text, "source": reply.source,
                                 "intent": reply.intent})
