import cv2
import time
from deepface import DeepFace
import numpy as np

# Settings
DETECTOR_BACKEND = 'opencv'   # options: 'opencv','mtcnn','retinaface' etc.
ACTIONS = ['emotion']         # we only need emotion
FRAME_WIDTH = 640             # resize frame width for speed (keeps aspect)
CONFIDENCE_THRESHOLD = 0.0    # unused here but left for future use

def analyze_frame(frame):
    # DeepFace expects RGB images
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    try:
        # analyze returns a dict (or list for multiple faces) with emotion predictions
        analysis = DeepFace.analyze(rgb, actions=ACTIONS, detector_backend=DETECTOR_BACKEND, enforce_detection=False)
        return analysis
    except Exception as e:
        # in case of errors (model not downloaded yet / others), return None
        # printing error helps debugging
        print('DeepFace error:', e)
        return None

def draw_results(frame, analysis):
    if analysis is None:
        return frame
    h, w = frame.shape[:2]

    # DeepFace may return a list (multiple faces) or a single dict for one face
    faces = analysis if isinstance(analysis, list) else [analysis]

    for face in faces:
        region = face.get('region', None)
        if region:
            x, y, w_box, h_box = region['x'], region['y'], region['w'], region['h']
            # clamp coords
            x, y = max(0, x), max(0, y)
            x2, y2 = x + w_box, y + h_box
            cv2.rectangle(frame, (x, y), (x2, y2), (0, 255, 0), 2)
            dominant_emotion = face.get('dominant_emotion', 'N/A')
            score = face.get('emotion', {}).get(dominant_emotion, None)
            label = f"{dominant_emotion}" if score is None else f"{dominant_emotion} ({score:.0f}%)"
            # put label above the box
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2, cv2.LINE_AA)
        else:
            # if no region provided, try to place label top-left
            dominant_emotion = face.get('dominant_emotion', 'N/A')
            label = dominant_emotion
            cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2, cv2.LINE_AA)

    return frame

def main():
    # open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print('Could not open webcam.')
        return

    prev_time = 0
    analyze_every_n_frames = 1  # analyze every 3rd frame to reduce latency while staying responsive
    frame_idx = 0
    latest_analysis = None

    print('Starting webcam. Press q to quit.')
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # resize for speed but keep original for drawing (we'll resize and keep scale factor)
        h0, w0 = frame.shape[:2]
        scale = FRAME_WIDTH / float(w0) if w0 > FRAME_WIDTH else 1.0
        if scale != 1.0:
            small = cv2.resize(frame, (int(w0*scale), int(h0*scale)))
        else:
            small = frame.copy()

        # analyze every N frames
        if frame_idx % analyze_every_n_frames == 0:
            analysis = analyze_frame(small)
            latest_analysis = analysis

        # draw results on the original frame (scale regions back up if necessary)
        if latest_analysis is not None and scale != 1.0:
            # scale up region coordinates DeepFace returned (if any)
            def scale_region(obj):
                if not isinstance(obj, dict):
                    return obj
                if 'region' in obj and obj['region']:
                    obj = obj.copy()
                    reg = obj['region'].copy()
                    reg['x'] = int(reg['x'] / scale)
                    reg['y'] = int(reg['y'] / scale)
                    reg['w'] = int(reg['w'] / scale)
                    reg['h'] = int(reg['h'] / scale)
                    obj['region'] = reg
                return obj
            if isinstance(latest_analysis, list):
                scaled = [scale_region(a) for a in latest_analysis]
            else:
                scaled = scale_region(latest_analysis)
        else:
            scaled = latest_analysis

        out_frame = draw_results(frame, scaled)

        # show FPS
        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time) if prev_time else 0.0
        prev_time = curr_time
        cv2.putText(out_frame, f'FPS: {fps:.1f}', (10, out_frame.shape[0]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)

        cv2.imshow('Real-Time Facial Emotion Detector (DeepFace)', out_frame)
        frame_idx += 1

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
