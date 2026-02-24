Real-Time Facial Emotion Detection (DeepFace)
-------------------------------------------

Files in this folder:
- main.py            : The demo program. Runs webcam, shows bounding boxes + emotion labels.
- requirements.txt   : Python dependencies to install.
- sample_images/     : (optional) example images for offline testing.

Quick setup (Cursor or local machine):
1. Open Cursor and add this project folder (or upload the zip contents).
2. Create and activate a Python virtual environment (recommended):
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS / Linux:
   source venv/bin/activate
3. Install dependencies:
   pip install --upgrade pip
   pip install -r requirements.txt
   NOTE: TensorFlow will be installed via pip; choose the CPU version if you don't have GPU.
4. Run the demo:
   python main.py
5. A webcam window will open. Press 'q' to quit.
6. The first run may download pre-trained model weights (DeepFace) — this requires an internet connection.

Notes and tips:
- This project uses the DeepFace library (open-source). Model weights download is automatic on first run.
- If DeepFace fails to download a model due to firewall, run DeepFace.analyze once on an image while connected to internet, or manually download weights.
- For faster performance, you can reduce analyze_every_n_frames in main.py to a higher number.
- If your webcam index is not 0, change cv2.VideoCapture(0) to the correct index.
