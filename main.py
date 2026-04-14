"""
Entry point for the Flask API.
"""

from app import app

if __name__ == "__main__":
    print("Starting Asthma Severity Prediction API at http://localhost:5000")
    app.run(debug=False, port=5000, host="0.0.0.0")
