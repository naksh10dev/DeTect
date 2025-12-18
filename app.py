import os
from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename
from model_handler import predict_scan 

app = Flask(__name__)

# Setup upload folder
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return redirect(url_for('index'))
    file = request.files['file']
    if file.filename == '':
        return redirect(url_for('index'))

    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        try:
            result = predict_scan(filepath)
            return render_template('result.html', data=result)
        except Exception as e:
            return f"Error analyzing scan: {e}"

# Added this to stop the 'faq' BuildError
@app.route('/faq')
def faq():
    return "DeTect FAQ: This page is under construction."

if __name__ == '__main__':
    app.run(debug=True, port=5000)