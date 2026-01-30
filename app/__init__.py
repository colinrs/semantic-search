from flask import Flask
from app.config import get_config


def create_app(config=None) -> Flask:
    app = Flask(__name__)
    config_obj = config or get_config()
    app.config.from_object(config_obj)

    from app.api.routes import api_bp
    app.register_blueprint(api_bp, url_prefix="/api/v1")

    @app.route("/")
    def index():
        return {"status": "ok", "message": "Semantic Search API"}

    return app
