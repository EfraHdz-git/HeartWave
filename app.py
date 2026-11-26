from flask import Flask, render_template, request, jsonify
import os
import sys
import logging
from werkzeug.utils import secure_filename
from processors.audio import load_audio, extract_heart_sound_features, generate_visualizations
from analysis.detector import detect_abnormalities
from analysis.openai_summary import generate_clinical_summary

# Initialize Flask
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads/'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Bundled demo recordings (Wikimedia Commons, CC BY-SA 4.0, trimmed to 15 s mono; credits shown on the page).
SAMPLE_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'samples')
SAMPLES = {
    'normal': 'normal_heartbeat.wav',      # "Emily's heartbeat" by EmilyHopeS
    'irregular': 'irregular_heartbeat.wav',  # "Emma's irregular heartbeat" by EmilyHopeS
}

# Configure logger to flush logs to stdout/stderr
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.StreamHandler(sys.stderr)
    ]
)
logger = logging.getLogger(__name__)

@app.route('/')
def index():
    logger.info("Serving index page")
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    logger.info("Received request to /analyze")

    if 'file' not in request.files:
        logger.error("No file part in the request")
        return jsonify({"error": "No file part"}), 400

    file = request.files['file']
    if file.filename == '':
        logger.error("No selected file")
        return jsonify({"error": "No selected file"}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    logger.info(f"File saved to {filepath}")
    return run_analysis(filepath)


@app.route('/analyze-sample/<name>', methods=['POST'])
def analyze_sample(name):
    """One-click demo: analyze a bundled sample recording from disk."""
    if name not in SAMPLES:
        return jsonify({"error": "Unknown sample"}), 404
    return run_analysis(os.path.join(SAMPLE_FOLDER, SAMPLES[name]))


def run_analysis(filepath):
    try:
        logger.info("Loading audio...")
        audio, sr = load_audio(filepath)

        logger.info("Extracting features...")
        features = extract_heart_sound_features(audio, sr)

        logger.info("Generating visualizations...")
        visualizations = generate_visualizations(features, sr)

        logger.info("Detecting abnormalities...")
        detection_results = detect_abnormalities(features)

        logger.info("Generating clinical summary...")
        clinical_summary = generate_clinical_summary(features, detection_results)

        logger.info("Returning analysis response")
        return jsonify({
            "visualizations": visualizations,
            "detection_results": detection_results,
            "clinical_summary": clinical_summary,
            "heart_rate": features.get("tempo", 0)
        })

    except Exception as e:
        logger.exception("Unhandled exception during analysis")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    # Do NOT enable debug in production on Azure App Service
    app.run(debug=False)
