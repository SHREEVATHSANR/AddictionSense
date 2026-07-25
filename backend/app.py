from flask import Flask
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

@app.route("/")
def home():
    return {
        "project": "AddictionSense",
        "status": "API Running"
    }

@app.route("/health")
def health():
    return {
        "status": "Healthy"
    }

if __name__ == "__main__":
    app.run(debug=True)