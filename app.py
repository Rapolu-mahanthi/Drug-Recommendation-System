"""
Advanced Flask App - Drug Recommendation System
================================================
Endpoints:
  GET  /              → Main UI
  POST /api/recommend → Get drug recommendations
  GET  /api/stats     → Dataset statistics
  GET  /api/conditions → Top conditions list
  GET  /api/health    → Health check
"""

from flask import Flask, render_template, request, jsonify
import recommendation_engine as engine

app = Flask(__name__)

# ── Global model state ──────────────────────
df = None
tfidf = None
matrix = None
stats = None
top_conditions = []
model_ready = False


def load_model():
    global df, tfidf, matrix, stats, top_conditions, model_ready
    try:
        print("[INFO] Loading dataset...")
        df = engine.load_and_preprocess('drugsComTrain_raw.csv')
        print(f"[INFO] {len(df):,} records loaded.")
        print("[INFO] Building TF-IDF model...")
        tfidf, matrix = engine.build_model(df)
        stats = engine.get_stats(df)
        top_conditions = engine.get_top_conditions(df)
        model_ready = True
        print("[INFO] ✅ Model ready!")
    except FileNotFoundError:
        print("[ERROR] Dataset not found. Add 'drugsComTrain_raw.csv' to the project root.")
        model_ready = False


# ── Routes ───────────────────────────────────

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/api/health')
def health():
    return jsonify({'status': 'ok', 'model_ready': model_ready})


@app.route('/api/stats')
def get_stats():
    if not model_ready:
        return jsonify({'error': 'Model not loaded'}), 503
    return jsonify(stats)


@app.route('/api/conditions')
def get_conditions():
    return jsonify({'conditions': top_conditions})


@app.route('/api/recommend', methods=['POST'])
def recommend():
    if not model_ready:
        return jsonify({'error': 'Model not loaded. Please add the dataset.'}), 503

    data = request.get_json()
    condition = data.get('condition', '').strip()
    top_n = int(data.get('top_n', 6))

    if not condition:
        return jsonify({'error': 'Please enter a condition or symptom.'}), 400

    if len(condition) < 2:
        return jsonify({'error': 'Please enter a more specific condition.'}), 400

    results = engine.recommend(condition, df, tfidf, matrix, top_n=top_n)

    if not results:
        return jsonify({
            'drugs': [],
            'message': 'No strong matches found. Try a different or simpler condition.'
        })

    return jsonify({
        'drugs': results,
        'query': condition,
        'count': len(results)
    })


if __name__ == '__main__':
    load_model()
    app.run(debug=True, port=5000)
