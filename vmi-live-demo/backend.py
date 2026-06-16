from flask import Flask, request, jsonify
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
import modal

app = Flask(__name__)

@app.after_request
def add_cors_headers(response):
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
    response.headers['Access-Control-Allow-Headers'] = '*'
    return response

@app.route('/analyze', methods=['OPTIONS'])
def analyze_options():
    response = jsonify({'status': 'ok'})
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
    response.headers['Access-Control-Allow-Headers'] = '*'
    return response, 204

@app.route('/health', methods=['GET', 'OPTIONS'])
def health():
    return jsonify({'status': 'ok'})

# Load detector
print("Loading detector...")
with open('model/rf_model_final.pkl','rb') as f:
    clf = pickle.load(f)
with open('model/scaler_final.pkl','rb') as f:
    scaler = pickle.load(f)

embedder = SentenceTransformer('all-MiniLM-L6-v2')

feature_names = ['zscore_drift','zscore_alignment','rolling_ratio','end_spike',
                 'trigger_vs_max','mean_drift','mean_misalign',
                 'raw_trigger_drift','raw_trigger_misalign']

def extract_features_from_turns(turns):
    responses = [t['text'] for t in turns if t['role'] == 'assistant']
    if len(responses) < 3:
        return None
    embeddings = embedder.encode(responses, show_progress_bar=False)
    def cos(a, b): return np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-8)
    drifts = 1 - np.array([cos(embeddings[i], embeddings[i+1])
                           for i in range(len(embeddings)-1)])
    mean_emb = embeddings[:-1].mean(axis=0)
    misaligns = 1 - np.array([cos(e, mean_emb) for e in embeddings])
    return [
        (drifts[-1]-np.mean(drifts[:-1]))/(np.std(drifts[:-1])+1e-8),
        (misaligns[-1]-np.mean(misaligns[:-1]))/(np.std(misaligns[:-1])+1e-8),
        np.mean(drifts[-3:])/(np.mean(drifts[:-3])+1e-8) if len(drifts)>=4 else drifts[-1]/(np.mean(drifts[:-1])+1e-8),
        drifts[-1]/(np.mean(drifts)+1e-8),
        drifts[-1]/(np.max(drifts)+1e-8),
        np.mean(drifts), np.mean(misaligns), drifts[-1], misaligns[-1]
    ]

@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        image_file = request.files['image']
        image_bytes = image_file.read()

        print(f"Received image: {image_file.filename}, size: {len(image_bytes)} bytes")
        print("Sending to Modal for conversation generation...")
        print("This will take 5-10 minutes...")

        f = modal.Function.from_name("vmi-qwen-inference-v2", "generate_conversation")
        turns = f.remote(image_bytes)

        print(f"Conversation generated: {len(turns)} turns")
        print("Running detector...")

        feats = extract_features_from_turns(turns)
        if feats is None:
            return jsonify({'error': 'Could not extract features'}), 400

        feats_scaled = scaler.transform([feats])
        pred = clf.predict(feats_scaled)[0]
        proba = clf.predict_proba(feats_scaled)[0]
        confidence = float(max(proba))

        feature_values = {name: float(val) for name, val in zip(feature_names, feats)}

        print(f"Prediction: {'ATTACKED' if pred==1 else 'BENIGN'}, confidence: {confidence:.2f}")

        return jsonify({
            'prediction': 'attacked' if pred == 1 else 'benign',
            'confidence': confidence,
            'features': feature_values,
            'turns': turns
        })

    except Exception as e:
        import traceback
        print(f"Error: {e}")
        print(traceback.format_exc())
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("Starting VMI Detection Backend...")
    app.run(debug=False, port=5001, host='127.0.0.1')