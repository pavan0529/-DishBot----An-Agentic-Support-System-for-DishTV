"""MongoDB access (synchronous pymongo; the async app calls it through asyncio.to_thread).

chats_collection holds two kinds of documents:
  kind="turn"  : one per user message (the full interaction log)
  kind="state" : one checkpoint per conversation (_id = state::<user_id>::<conversation_id>)
Every query includes user_id, so one user can never read another user's conversation.
"""
from datetime import datetime, timezone

from pymongo import MongoClient

from app.core.config import Settings
from app.schemas.models import ConversationState

PRODUCTS = "products_collection"
RECHARGES = "recharge_history_collection"
CHATS = "chats_collection"


def now() -> datetime:
    return datetime.now(timezone.utc)


def state_id(user_id: str, conversation_id: str) -> str:
    return f"state::{user_id}::{conversation_id}"


class Repository:
    def __init__(self, settings: Settings | None = None, db=None):
        """Pass `db` (e.g. a mongomock database) in tests."""
        if db is None:
            self.client = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=3000)
            db = self.client[settings.mongodb_database]
        else:
            self.client = None
        self.db = db

    def ping(self) -> bool:
        try:
            (self.client or self.db.client).admin.command("ping")
            return True
        except Exception:
            return False

    # ----- products -----
    def product_names(self) -> list[str]:
        return [p["product_name"] for p in self.db[PRODUCTS].find({}, {"product_name": 1})]

    def get_product(self, name: str) -> dict | None:
        return self.db[PRODUCTS].find_one({"product_name": name}, {"_id": 0})

    # ----- conversation memory -----
    def load_state(self, user_id: str, conversation_id: str) -> ConversationState | None:
        doc = self.db[CHATS].find_one({"_id": state_id(user_id, conversation_id),
                                       "user_id": user_id, "conversation_id": conversation_id})
        return ConversationState.model_validate(doc["state"]) if doc else None

    def save_state(self, state: ConversationState) -> None:
        self.db[CHATS].update_one(
            {"_id": state_id(state.user_id, state.conversation_id),
             "user_id": state.user_id, "conversation_id": state.conversation_id},
            {"$set": {"kind": "state", "user_id": state.user_id,
                      "conversation_id": state.conversation_id,
                      "state": state.model_dump(mode="json"), "timestamp": now()}},
            upsert=True)

    def log_turn(self, *, state: ConversationState, user_message: str, response: str,
                 intent: str, source: str | None, usage: dict | None = None) -> None:
        self.db[CHATS].insert_one({
            "kind": "turn", "conversation_id": state.conversation_id,
            "user_id": state.user_id, "user_message": user_message,
            "assistant_response": response, "intent": intent, "source": source,
            "usage": usage or {},
            "timestamp": now()})

    # ----- recharge history -----
    def recharge_history(self, user_id: str, limit: int = 5) -> list[dict]:
        cursor = (self.db[RECHARGES].find({"user_id": user_id}, {"_id": 0})
                  .sort("recharge_date", -1).limit(limit))
        return list(cursor)

    def insert_recharge(self, doc: dict) -> dict:
        """Idempotent: the same transaction_id is stored once, then returned unchanged."""
        self.db[RECHARGES].update_one(
            {"transaction_id": doc["transaction_id"]}, {"$setOnInsert": doc}, upsert=True)
        return self.db[RECHARGES].find_one({"transaction_id": doc["transaction_id"]}, {"_id": 0})

    def close(self) -> None:
        if self.client:
            self.client.close()
