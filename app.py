from flask import Flask, render_template, request, redirect, url_for, flash, send_from_directory
from werkzeug.utils import secure_filename
import os
import secrets
import logging
from arsalan import run_workflow

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['SECRET_KEY'] = secrets.token_hex(16)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'outputs'
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(os.path.join('static', 'outputs'), exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

@app.route('/uploads/<path:filename>')
def serve_uploaded_file(filename):
    """Serve files from the uploads folder."""
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'person_image' not in request.files or 'garment_image' not in request.files or 'cloth_type' not in request.form:
            flash('Please upload both images and select a cloth type.')
            return redirect(request.url)

        person_file = request.files['person_image']
        garment_file = request.files['garment_image']
        cloth_type = request.form['cloth_type']

        if person_file.filename == '' or garment_file.filename == '':
            flash('Please select both images.')
            return redirect(request.url)

        if not (allowed_file(person_file.filename) and allowed_file(garment_file.filename)):
            flash('Invalid file format. Only PNG, JPG, and JPEG are allowed.')
            return redirect(request.url)

        if cloth_type not in ['upper', 'lower']:
            flash('Invalid cloth type. Please select either Upper or Lower.')
            return redirect(request.url)

        person_filename = secure_filename(person_file.filename)
        garment_filename = secure_filename(garment_file.filename)
        person_path = os.path.join(app.config['UPLOAD_FOLDER'], person_filename).replace("\\", "/")
        garment_path = os.path.join(app.config['UPLOAD_FOLDER'], garment_filename).replace("\\", "/")

        person_file.save(person_path)
        garment_file.save(garment_path)

        try:
            # Set loading state
            session = request.environ.get('session', {})
            session['loading'] = True
            output_images = run_workflow(person_path, garment_path, cloth_type)
            session['loading'] = False
            logger.info(f"Output images received: {output_images}")
            # Pass uploaded and output image paths to the template
            return render_template(
                'index.html',
                output_images=output_images,
                loading=False,
                person_image=os.path.join('Uploads', person_filename).replace("\\", "/"),
                garment_image=os.path.join('Uploads', garment_filename).replace("\\", "/")
            )
        except Exception as e:
            session['loading'] = False
            logger.error(f"Error processing images: {str(e)}")
            flash(f'Error processing images: {str(e)}')
            return redirect(request.url)

    return render_template('index.html', output_images=None, loading=False, person_image=None, garment_image=None)

if __name__ == '__main__':
    app.run(debug=True)