from flask import Flask, request, jsonify
from sentence_transformers import SentenceTransformer, util
import torch

app = Flask(__name__)
model = SentenceTransformer('distiluse-base-multilingual-cased-v1')

@app.route("/compare", methods=["POST"])
def compare():
    data = request.get_json()
    text1 = data.get("text1")
    text2 = data.get("text2")

    if not text1 or not text2:
        return jsonify({"error": "Both text1 and text2 are required."}), 400

    emb1 = model.encode(text1, convert_to_tensor=True)
    emb2 = model.encode(text2, convert_to_tensor=True)
    cosine_sim = util.pytorch_cos_sim(emb1, emb2).item()
    score_100 = round(cosine_sim * 100, 2)

    return jsonify({
        "cosine_similarity": round(cosine_sim, 4),
        "score_100": score_100
    })

@app.route("/", methods=["GET"])
def health():
    return "Kannada-English Similarity API is running."

if __name__ == "__main__":
    app.run(debug=True)
