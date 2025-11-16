import io
from flask import Flask, request, render_template_string, jsonify
from joblib import load
from PIL import Image
import numpy as np

app = Flask(__name__)
model_obj = load('savedmodel.pth')
model = model_obj['model']

INDEX_HTML = """
<!doctype html>
<title>Olivetti Face Predictor</title>
<h1>Upload a 64x64 grayscale image (PNG/JPG)</h1>
<form method=post enctype=multipart/form-data action="/predict">
  <input type=file name=file>
  <input type=submit value=Upload>
</form>
"""

@app.route('/')
def index():
    return render_template_string(INDEX_HTML)

def preprocess_image(file_stream):
    img = Image.open(io.BytesIO(file_stream)).convert('L')
    img = img.resize((64,64))
    arr = np.array(img, dtype=np.float32) / 255.0
    return arr.reshape(1, -1)

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return "No file uploaded", 400
    f = request.files['file']
    data = f.read()
    X = preprocess_image(data)
    pred = model.predict(X)[0]
    return jsonify({'predicted_class': int(pred)})

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, debug=True)
