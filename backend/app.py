import os
import sqlite3
#from tensorflow import keras
import tensorflow as tf
from tensorflow import keras

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS

# ----------------- Config -----------------
UPLOAD_FOLDER = "uploads"
DB_PATH = "signature.db"
MODEL_PATH = "siamese_signature_model_4.keras"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
CORS(app)

# ----------------- Custom Layers -----------------

@tf.keras.utils.register_keras_serializable()
class L1Distance(tf.keras.layers.Layer):
    def call(self, inputs):
        x, y = inputs
        return tf.abs(x - y)

@tf.keras.utils.register_keras_serializable()
class L2Normalization(tf.keras.layers.Layer):
    def call(self, inputs):
        return tf.nn.l2_normalize(inputs, axis=-1)
# ----------------- Load Siamese Model -----------------
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")

siamese_model = keras.models.load_model(
    MODEL_PATH,
    custom_objects={
        "L1Distance": L1Distance,
        "L2Normalization": L2Normalization
    },
    safe_mode=False
)

# ----------------- Image Preprocessing -----------------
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


# ----------------- Database Init -----------------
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

# ----------------- Routes -----------------
@app.route("/upload-signature", methods=["POST"])
def upload_signature():
    username = request.form.get("username")
    if not username:
        return jsonify({"message": "Username is required"}), 400

    if "signature" not in request.files:
        return jsonify({"message": "No file uploaded"}), 400

    file = request.files["signature"]
    if file.filename == "":
        return jsonify({"message": "Empty filename"}), 400

    # Save file
    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    # Store in SQLite
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO signatures (username, filename, filepath) VALUES (?, ?, ?)",
        (username, file.filename, filepath)
    )
    conn.commit()
    conn.close()

    return jsonify({"message": "Signature uploaded successfully!"}), 200



@app.route("/get-signature/<int:sig_id>", methods=["GET"])
def get_signature(sig_id):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT filepath FROM signatures WHERE id = ?", (sig_id,))
    row = cursor.fetchone()
    conn.close()
    if not row:
        return jsonify({"message": "Signature not found"}), 404
    return send_file(row[0], mimetype="image/png")

@app.route("/verify-signature", methods=["POST"])
def verify_signature():
    # Option 1: Compare two uploaded files
    if "file1" in request.files and "file2" in request.files:
        f1 = request.files["file1"]
        f2 = request.files["file2"]
        path1 = os.path.join(UPLOAD_FOLDER, f1.filename)
        path2 = os.path.join(UPLOAD_FOLDER, f2.filename)
        f1.save(path1)
        f2.save(path2)
        score, result = predict_similarity(path1, path2)
        return jsonify({"similarity_score": score, "result": result})

    # Option 2: Compare uploaded signature with stored one
    username = request.form.get("username")
    if username and "signature" in request.files:
        file = request.files["signature"]
        uploaded_path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(uploaded_path)

        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute(
            "SELECT filepath FROM signatures WHERE username = ? ORDER BY id DESC LIMIT 1",
            (username,)
        )
        row = cursor.fetchone()
        conn.close()

        if not row:
            return jsonify({"message": "No stored signature for this user"}), 404

        stored_path = row[0]
        score, result = predict_similarity(uploaded_path, stored_path)
        return jsonify({"similarity_score": score, "result": result})

    return jsonify({"message": "Invalid request"}), 400


# ----------------- Run App -----------------
if __name__ == "__main__":
    app.run(debug=True, port=5000)
