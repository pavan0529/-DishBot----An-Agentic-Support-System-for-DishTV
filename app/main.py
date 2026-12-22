"""FastAPI application factory entry point."""
from app.api.v1.routes import create_app

app = create_app()
