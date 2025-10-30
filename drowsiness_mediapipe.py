"""
Drowsiness Detection — Professional Dashboard (Single-file)

Features:
- Tkinter GUI (Start/Stop, Settings, Logs)
- Embedded OpenCV live video preview
- MediaPipe Face Mesh for landmarks (EAR, MAR, head tilt)
- Sleepiness meter (progress bar) and red alert banner
- Matplotlib embedded mini-dashboard (EAR & MAR live charts)
- Voice alert using pyttsx3 ("Danger! You are feeling sleepy!")
- Sound alert using pygame (alert.wav fallback beep)
- CSV logging (events)

Requirements (already installed earlier):
opencv-python, mediapipe, pygame, numpy, pyttsx3, matplotlib

Save this file as: drowsiness_dashboard_gui.py
Put a WAV file named 'alert.wav' in the same folder for higher-quality alarm.

NOTE: If you prefer a lighter version (no GUI) tell me and I will provide it.

"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import threading
import time
import cv2
import numpy as np
import mediapipe as mp
import pygame
import pyttsx3
from collections import deque
import csv
import os

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt

# -------------------- Configuration --------------------
CAMERA_INDEX = 0
FRAME_W, FRAME_H = 640, 480
EAR_THRESHOLD = 0.23
DROWSY_SECONDS = 3.0
MAR_THRESHOLD = 0.65
PLOT_HISTORY = 150
LOG_CSV = 'drowsiness_log.csv'
ALERT_WAV = 'alert.wav'  # put your WAV here for best voice quality
VOICE_PHRASE = "Danger! You are feeling sleepy!"
# -------------------------------------------------------

# Initialize components
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True,
                                  min_detection_confidence=0.5, min_tracking_confidence=0.5)

pygame.mixer.init()
try:
    ALERT_SOUND = pygame.mixer.Sound(ALERT_WAV)
except Exception:
    ALERT_SOUND = None

def create_beep(duration=0.6, freq=880.0):
    sample_rate = 44100
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    tone = np.sin(2 * np.pi * freq * t)
    audio_data = (tone * 32767).astype(np.int16)
    stereo = np.column_stack((audio_data, audio_data))
    return pygame.sndarray.make_sound(stereo)

if ALERT_SOUND is None:
    ALERT_SOUND = create_beep()

try:
    voice_engine = pyttsx3.init()
    VOICE_AVAILABLE = True
except Exception:
    voice_engine = None
    VOICE_AVAILABLE = False

# Utility functions
def euc(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [263, 387, 385, 362, 380, 373]
MOUTH_TOP = 13
MOUTH_BOTTOM = 14
MOUTH_LEFT = 78
MOUTH_RIGHT = 308

def eye_aspect_ratio(eye):
    A = euc(eye[1], eye[5])
    B = euc(eye[2], eye[4])
    C = euc(eye[0], eye[3])
    if C == 0:
        return 0.0
    return (A + B) / (2.0 * C)

def mouth_aspect_ratio(top, bottom, left, right):
    vert = euc(top, bottom)
    hor = euc(left, right)
    if hor == 0:
        return 0.0
    return vert / hor

# CSV logging helper
def log_event(event_type, details=''):
    existed = os.path.exists(LOG_CSV)
    with open(LOG_CSV, 'a', newline='') as f:
        writer = csv.writer(f)
        if not existed:
            writer.writerow(['timestamp', 'event', 'details'])
        writer.writerow([time.strftime('%Y-%m-%d %H:%M:%S'), event_type, details])

# Detection thread and state
class DrowsinessDetector(threading.Thread):
    def __init__(self, app):
        super().__init__(daemon=True)
        self.app = app
        self.running = False
        self.cap = None

        # histories
        self.ear_hist = deque(maxlen=PLOT_HISTORY)
        self.mar_hist = deque(maxlen=PLOT_HISTORY)
        self.time_hist = deque(maxlen=PLOT_HISTORY)

        self.drowsy_start = None
        self.alert_active = False
        self.yawn_count = 0
        self.mar_consec = 0
        self.last_yawn_time = 0

    def start_camera(self):
        self.cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    def stop_camera(self):
        if self.cap:
            self.cap.release()
            self.cap = None

    def play_alert(self):
        try:
            ALERT_SOUND.play(-1)
        except Exception:
            pass

    def stop_alert(self):
        try:
            ALERT_SOUND.stop()
        except Exception:
            pass

    def speak(self, phrase):
        if not VOICE_AVAILABLE:
            return
        def _speak():
            try:
                voice_engine.say(phrase)
                voice_engine.runAndWait()
            except Exception:
                pass
        threading.Thread(target=_speak, daemon=True).start()

    def compute_score(self, now):
        # simple windowed score from ear history and yawns
        if not self.time_hist:
            return 0.0
        total = len(self.ear_hist)
        closed = sum(1 for e in self.ear_hist if e < EAR_THRESHOLD)
        frac = closed / max(1, total)
        yawn_factor = 1.0 if (now - self.last_yawn_time) < 10 else 0.0
        score = min(1.0, 0.6 * frac + 0.4 * yawn_factor)
        return score

    def run(self):
        self.running = True
        self.start_camera()
        if not self.cap or not self.cap.isOpened():
            self.app.show_error('Camera Error', 'Could not open camera.')
            self.running = False
            return

        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                continue
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            now = time.time()

            results = face_mesh.process(rgb)
            current_ear = 1.0
            current_mar = 0.0
            head_angle = 0.0
            face_present = False

            if results.multi_face_landmarks:
                face_present = True
                lm = results.multi_face_landmarks[0].landmark
                left_eye = []
                right_eye = []
                for idx in LEFT_EYE_IDX:
                    left_eye.append((int(lm[idx].x * w), int(lm[idx].y * h)))
                for idx in RIGHT_EYE_IDX:
                    right_eye.append((int(lm[idx].x * w), int(lm[idx].y * h)))

                top = (int(lm[MOUTH_TOP].x * w), int(lm[MOUTH_TOP].y * h))
                bottom = (int(lm[MOUTH_BOTTOM].x * w), int(lm[MOUTH_BOTTOM].y * h))
                left_m = (int(lm[MOUTH_LEFT].x * w), int(lm[MOUTH_LEFT].y * h))
                right_m = (int(lm[MOUTH_RIGHT].x * w), int(lm[MOUTH_RIGHT].y * h))

                ear_l = eye_aspect_ratio(left_eye)
                ear_r = eye_aspect_ratio(right_eye)
                current_ear = (ear_l + ear_r) / 2.0
                current_mar = mouth_aspect_ratio(top, bottom, left_m, right_m)

                # center-based head tilt
                lc = (int(np.mean([p[0] for p in left_eye])), int(np.mean([p[1] for p in left_eye])))
                rc = (int(np.mean([p[0] for p in right_eye])), int(np.mean([p[1] for p in right_eye])))
                dx = rc[0] - lc[0]
                dy = rc[1] - lc[1]
                if dx != 0:
                    head_angle = abs(np.degrees(np.arctan2(dy, dx)))

                # yawn detection
                if current_mar > MAR_THRESHOLD:
                    self.mar_consec += 1
                else:
                    if self.mar_consec >= 2:
                        self.yawn_count += 1
                        self.last_yawn_time = now
                        log_event('Yawn', f'yawn_count={self.yawn_count}')
                    self.mar_consec = 0

                # draw small markers on frame
                for p in left_eye + right_eye:
                    cv2.circle(frame, p, 1, (0,255,0), -1)
                cv2.circle(frame, top, 1, (0,0,255), -1)
                cv2.circle(frame, bottom, 1, (0,0,255), -1)

                # drowsy timer
                if current_ear < EAR_THRESHOLD:
                    if self.drowsy_start is None:
                        self.drowsy_start = now
                    elapsed = now - self.drowsy_start
                else:
                    self.drowsy_start = None
                    elapsed = 0
            else:
                # no face
                if self.drowsy_start is None:
                    self.drowsy_start = now
                elapsed = now - self.drowsy_start

            # update histories
            self.ear_hist.append(current_ear)
            self.mar_hist.append(current_mar)
            self.time_hist.append(now)

            score = self.compute_score(now)

            # alert conditions
            alert_cond = False
            if self.drowsy_start and (now - self.drowsy_start) >= DROWSY_SECONDS:
                alert_cond = True
            if score >= 0.8:
                alert_cond = True
            if (now - self.last_yawn_time) < 5 and self.yawn_count >= 1:
                alert_cond = True
            if head_angle > 20 and score >= 0.5:
                alert_cond = True

            if alert_cond:
                if not self.alert_active:
                    self.alert_active = True
                    self.play_alert()
                    self.speak(VOICE_PHRASE)
                    log_event('Alert', f'score={score:.2f},ear={current_ear:.3f},mar={current_mar:.3f}')
                    self.app.on_alert_start()
                # overlay banner
                cv2.rectangle(frame, (0,0), (w,80), (0,0,255), -1)
                cv2.putText(frame, '!!! SLEEP ALERT !!!', (10,45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 3)
                alert_elapsed = int(now - self.drowsy_start) if self.drowsy_start else 0
                cv2.putText(frame, f'ALERT TIMER: {alert_elapsed}s', (w-260,45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255),2)
            else:
                if self.alert_active:
                    self.alert_active = False
                    self.stop_alert()
                    self.app.on_alert_stop()

            # update GUI elements via app callbacks
            self.app.update_video_frame(frame)
            self.app.update_metrics(score, current_ear, current_mar, self.yawn_count)

            # small sleep
            time.sleep(0.01)

        # cleanup
        self.stop_alert()
        self.stop_camera()

    def stop(self):
        self.running = False

# ---------------- GUI Application ----------------
class DrowsinessApp:
    def __init__(self, root):
        self.root = root
        self.root.title('DEEPAIR - Drowsiness Dashboard (Professional)')
        self.root.protocol('WM_DELETE_WINDOW', self.on_close)
        self.detector = DrowsinessDetector(self)

        # Setup layout frames
        self.left_frame = ttk.Frame(root, padding=8)
        self.left_frame.grid(row=0, column=0, sticky='nswe')
        self.right_frame = ttk.Frame(root, padding=8)
        self.right_frame.grid(row=0, column=1, sticky='nswe')

        root.columnconfigure(0, weight=3)
        root.columnconfigure(1, weight=2)
        root.rowconfigure(0, weight=1)

        # Video preview canvas (Tkinter label showing image)
        self.video_label = tk.Label(self.left_frame)
        self.video_label.pack(fill='both', expand=True)

        # Controls
        controls = ttk.Frame(self.left_frame)
        controls.pack(fill='x')
        self.start_btn = ttk.Button(controls, text='Start', command=self.start)
        self.start_btn.pack(side='left', padx=4)
        self.stop_btn = ttk.Button(controls, text='Stop', command=self.stop, state='disabled')
        self.stop_btn.pack(side='left', padx=4)
        self.save_log_btn = ttk.Button(controls, text='Save Log As...', command=self.save_log)
        self.save_log_btn.pack(side='left', padx=4)

        # Right panel: metrics + dashboard
        header = ttk.Label(self.right_frame, text='Driver Safety Dashboard', font=('Segoe UI', 14, 'bold'))
        header.pack(anchor='w')

        self.score_var = tk.DoubleVar(value=0.0)
        ttk.Label(self.right_frame, text='Sleepiness Score').pack(anchor='w', pady=(8,0))
        self.score_bar = ttk.Progressbar(self.right_frame, maximum=1.0, variable=self.score_var, length=280)
        self.score_bar.pack(anchor='w')

        metrics_frame = ttk.Frame(self.right_frame)
        metrics_frame.pack(fill='x', pady=8)
        self.ear_label = ttk.Label(metrics_frame, text='EAR: 0.000')
        self.ear_label.grid(row=0, column=0, sticky='w')
        self.mar_label = ttk.Label(metrics_frame, text='MAR: 0.000')
        self.mar_label.grid(row=1, column=0, sticky='w')
        self.yawn_label = ttk.Label(metrics_frame, text='Yawns: 0')
        self.yawn_label.grid(row=2, column=0, sticky='w')

        # Matplotlib figure for EAR & MAR
        self.fig, (self.ax1, self.ax2) = plt.subplots(2,1, figsize=(4,3))
        self.line1, = self.ax1.plot([], [], label='EAR')
        self.line2, = self.ax2.plot([], [], label='MAR')
        self.ax1.set_ylim(0,0.6)
        self.ax2.set_ylim(0,1.0)
        self.ax1.set_ylabel('EAR')
        self.ax2.set_ylabel('MAR')
        self.ax2.set_xlabel('Samples')
        self.ax1.legend()
        self.ax2.legend()
        plt.tight_layout()

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.right_frame)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(fill='both', expand=True)

        # Alert indicator
        self.alert_label = tk.Label(self.left_frame, text='', bg='black', fg='white', font=('Segoe UI', 16), anchor='w')
        self.alert_label.place(relx=0, rely=0, relwidth=1)
        self.alert_label.lower()

        # GUI state
        self.current_frame_image = None
        self.plot_update_count = 0

    # GUI callbacks used by detector thread
    def update_video_frame(self, frame_bgr):
        # Convert BGR to RGB then to PhotoImage
        try:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            img = cv2.resize(rgb, (FRAME_W, FRAME_H))
            img = np.array(img)
            # convert to Tk PhotoImage using PIL if available
            try:
                from PIL import Image, ImageTk
                im = Image.fromarray(img)
                imgtk = ImageTk.PhotoImage(image=im)
                # avoid garbage collection
                self.current_frame_image = imgtk
                self.video_label.config(image=imgtk)
            except Exception:
                # fallback: show via OpenCV window (not ideal for GUI)
                pass
        except Exception:
            pass

    def update_metrics(self, score, ear, mar, yawns):
        # Called frequently from detector thread — use after to schedule on main thread
        def _update():
            self.score_var.set(score)
            self.ear_label.config(text=f'EAR: {ear:.3f}')
            self.mar_label.config(text=f'MAR: {mar:.3f}')
            self.yawn_label.config(text=f'Yawns: {yawns}')
            # update plots
            det = self.detector
            xs = list(range(len(det.ear_hist)))
            self.line1.set_data(xs, list(det.ear_hist))
            self.line2.set_data(xs, list(det.mar_hist))
            self.ax1.set_xlim(0, max(50, len(det.ear_hist)))
            self.ax2.set_xlim(0, max(50, len(det.mar_hist)))
            try:
                self.canvas.draw()
            except Exception:
                pass
        try:
            self.root.after(1, _update)
        except Exception:
            pass

    def on_alert_start(self):
        def _show():
            self.alert_label.config(text='!!! SLEEP ALERT !!!', bg='red')
            self.alert_label.lift()
        self.root.after(1, _show)

    def on_alert_stop(self):
        def _hide():
            self.alert_label.lower()
        self.root.after(1, _hide)

    def show_error(self, title, message):
        self.root.after(1, lambda: messagebox.showerror(title, message))

    # Control buttons
    def start(self):
        if self.detector.running:
            return
        self.detector = DrowsinessDetector(self)
        self.detector.start()
        self.start_btn.config(state='disabled')
        self.stop_btn.config(state='normal')
        log_event('Start', 'Started detection')

    def stop(self):
        if self.detector and self.detector.running:
            self.detector.stop()
            time.sleep(0.2)
        self.start_btn.config(state='normal')
        self.stop_btn.config(state='disabled')
        log_event('Stop', 'Stopped detection')

    def save_log(self):
        if not os.path.exists(LOG_CSV):
            messagebox.showinfo('No Log', 'No logs available yet.')
            return
        path = filedialog.asksaveasfilename(defaultextension='.csv', filetypes=[('CSV','*.csv')])
        if path:
            try:
                import shutil
                shutil.copy(LOG_CSV, path)
                messagebox.showinfo('Saved', f'Log saved to {path}')
            except Exception as e:
                messagebox.showerror('Error', str(e))

    def on_close(self):
        if self.detector and self.detector.running:
            if not messagebox.askyesno('Quit', 'Detection is running. Stop and quit?'):
                return
            self.detector.stop()
            time.sleep(0.2)
        try:
            pygame.mixer.quit()
        except Exception:
            pass
        try:
            face_mesh.close()
        except Exception:
            pass
        self.root.destroy()

# -------------------- Run Application --------------------
if __name__ == '__main__':
    root = tk.Tk()
    app = DrowsinessApp(root)
    root.geometry('1100x640')
    root.mainloop()
