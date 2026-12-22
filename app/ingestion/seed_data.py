"""Seed MongoDB:  uv run python -m app.ingestion.seed_data

Safe to run repeatedly: records are upserted by a unique key and nothing is deleted.
"""
import json
from datetime import datetime, timezone

from pymongo import ASCENDING, MongoClient

from app.core.config import BASE_DIR, get_settings
from app.database.connection import CHATS, PRODUCTS, RECHARGES
from app.schemas.models import ProductDocument, RechargeTransaction

PRODUCTS_FILE = BASE_DIR / "data" / "products.json"

# DUMMY DATA for testing only. These are not real transactions or DishTV packs.
_DUMMY = [(1, 250, "Dummy Pack A", 5), (2, 300, "Dummy Pack B", 6), (3, 250, "Dummy Pack A", 7),
          (4, 450, "Dummy Pack C", 8), (5, 300, "Dummy Pack B", 9), (6, 450, "Dummy Pack C", 10)]


def dummy_transactions() -> list[RechargeTransaction]:
    return [
        RechargeTransaction(
            user_id="user_001", transaction_id=f"DUMMY-TXN-{number:03d}", amount=amount,
            package_name=package, status="success",
            recharge_date=datetime(2026, month, 5, tzinfo=timezone.utc))
        for number, amount, package, month in _DUMMY
    ]


def seed(db) -> dict:
    data = json.loads(PRODUCTS_FILE.read_text("utf-8"))

    existing = set(db.list_collection_names())
    for name in (PRODUCTS, RECHARGES, CHATS):
        if name not in existing:
            db.create_collection(name)
    db[PRODUCTS].create_index("product_name", unique=True)
    db[RECHARGES].create_index("transaction_id", unique=True)
    db[CHATS].create_index([("user_id", ASCENDING), ("conversation_id", ASCENDING),
                            ("timestamp", ASCENDING)])

    for item in data["products"]:
        product = ProductDocument.model_validate(item).model_dump(mode="json")
        db[PRODUCTS].update_one(
            {"product_name": product["product_name"]}, {"$set": product}, upsert=True)
    for transaction in dummy_transactions():
        db[RECHARGES].update_one(
            {"transaction_id": transaction.transaction_id},
            {"$setOnInsert": transaction.model_dump()}, upsert=True)

    return {
        "products": db[PRODUCTS].count_documents({}),
        "recharge_transactions": db[RECHARGES].count_documents({}),
        "blocked_products": data["blocked"],
    }


def main() -> None:
    settings = get_settings()
    client = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=5000)
    try:
        result = seed(client[settings.mongodb_database])
    finally:
        client.close()
    print(f"Products in database    : {result['products']} of 3 required")
    print(f"Dummy recharge records  : {result['recharge_transactions']}")
    for blocked in result["blocked_products"]:
        print(f"BLOCKED - {blocked['product_name']}: {blocked['reason']}")


if __name__ == "__main__":
    main()
