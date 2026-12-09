"""
Flask Backend Application
Serves as the orchestration layer between frontend, ML pipeline, and blockchain.
"""

import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, jsonify, request
from flask_cors import CORS
from backend.routes import register_routes

def create_app():
    app = Flask(__name__)
    CORS(app, resources={r"/api/*": {"origins": "*"}})
    
    # Register all API routes
    register_routes(app)
    
    @app.route("/")
    def index():
        return jsonify({
            "name": "AML Hybrid Detection Framework",
            "version": "1.0.0",
            "status": "running",
            "endpoints": {
                "POST /api/transaction": "Submit a transaction for analysis",
                "GET /api/transaction/<tx_id>": "Get transaction details",
                "GET /api/transactions": "List all transactions",
                "GET /api/suspicious": "List suspicious transactions",
                "GET /api/stats": "Dashboard statistics",
                "GET /api/health": "Health check",
            }
        })
    
    return app


if __name__ == "__main__":
    app = create_app()
    port = int(os.environ.get("FLASK_PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "true").lower() == "true"
    
    print(f"\n{'='*60}")
    print(f"AML Backend Server starting on http://127.0.0.1:{port}")
    print(f"{'='*60}\n")
    
    app.run(host="0.0.0.0", port=port, debug=debug)
