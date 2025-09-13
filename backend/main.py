import os
import sqlite3
import tensorflow as tf
from tensorflow import keras
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

# ---------------- Config ----------------
UPLOAD_FOLDER = "uploads"
DB_PATH = "signature.db"
MODEL_PATH = "siamese_signature_model_4.keras"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
CORS(app)

# ---------------- Custom Layers ----------------
@tf.keras.utils.register_keras_serializable()
class L1Distance(tf.keras.layers.Layer):
    def call(self, inputs):
        x, y = inputs
        return tf.abs(x - y)

@tf.keras.utils.register_keras_serializable()
class L2Normalization(tf.keras.layers.Layer):
    def call(self, inputs):
        return tf.nn.l2_normalize(inputs, axis=-1)

# ---------------- Load Siamese Model ----------------
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")

siamese_model = keras.models.load_model(
    MODEL_PATH,
    custom_objects={"L1Distance": L1Distance, "L2Normalization": L2Normalization},
    safe_mode=False
)

# ---------------- Database Init ----------------
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS signatures (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            filename TEXT NOT NULL,
            filepath TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()

init_db()

# ---------------- Helper Functions ----------------
def preprocess_image(path):
    image = tf.io.read_file(path)
    image = tf.image.decode_png(image, channels=1)
    image = tf.image.resize(image, [224, 224])
    image = tf.cast(image, tf.float32) / 255.0
    return image

def predict_similarity(img_path1, img_path2):
    img1 = tf.expand_dims(preprocess_image(img_path1), axis=0)
    img2 = tf.expand_dims(preprocess_image(img_path2), axis=0)
    prediction = siamese_model.predict([img1, img2])[0][0]
    return float(prediction), "Genuine" if prediction >= 0.5 else "Forged"

# ---------------- Routes ----------------
@app.route("/upload-signature", methods=["POST"])
def upload_signature():
    username = request.form.get("username")
    file = request.files.get("signature")
    if not username or not file:
        return jsonify({"message": "Username and signature file required"}), 400

    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO signatures (username, filename, filepath) VALUES (?, ?, ?)",
        (username, file.filename, filepath)
    )
    conn.commit()
    conn.close()

    return jsonify({"message": "Signature uploaded successfully!"}), 200

@app.route("/signature/<filename>")
def serve_signature(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

@app.route("/verify-signature", methods=["POST"])
def verify_signature():
    username = request.form.get("username")
    file = request.files.get("signature")
    if not username or not file:
        return jsonify({"message": "Username and signature file required"}), 400

    # Save uploaded signature
    uploaded_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(uploaded_path)

    # Fetch stored signature for user
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT filename, filepath FROM signatures WHERE username = ? ORDER BY id DESC LIMIT 1",
        (username,)
    )
    row = cursor.fetchone()
    conn.close()

    if not row:
        return jsonify({"message": "No stored signature for this user"}), 404

    stored_filename, stored_path = row

    # Predict similarity
    score, verdict = predict_similarity(uploaded_path, stored_path)

    return jsonify({
        "similarity_score": score,
        "result": verdict,
        "stored_signature": f"http://localhost:5000/signature/{stored_filename}"  # frontend can display
    })

# ---------------- Run App ----------------
if __name__ == "__main__":
    app.run(debug=True, port=5000)
