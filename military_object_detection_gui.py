import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
from PIL import Image, ImageTk
import numpy as np
import torch  # Import PyTorch for YOLOv5
import threading
import pygame
from pathlib import Path
import os

# Global flags and variables
stop_live = False
stop_video_flag = False
cap = None  # Global variable for video capture

# Initialize pygame mixer for sound alerts
pygame.mixer.init()

# Function to play alert sound
def play_alert_sound():
    if not os.path.exists("audio.mp3"):
        print("Alert sound file not found!")
        return
    try:
        pygame.mixer.music.load("audio.mp3")
        pygame.mixer.music.play()
    except Exception as e:
        print(f"Error playing alert sound: {e}")

# Function to load the YOLOv5 model
def load_model(weights="D:\\military\\yolov5\\yolov5.pt"):
    if not os.path.exists(weights):
        messagebox.showerror("Model Error", f"Model file not found: {weights}")
        return None
    try:
        print(f"Loading YOLOv5 model from: {weights}")
        model = torch.hub.load("D:\\military\\yolov5", "custom", path=weights, source="local")
        return model
    except Exception as e:
        messagebox.showerror("Model Error", f"Failed to load model: {e}")
        return None

# Load YOLOv5 model
model = load_model()

# Function to detect objects in an image
def detect_image(model, image_path):
    try:
        results = model(image_path)  # YOLOv5 inference
        image = results.render()[0]  # Get image with detections

        # Check for military vehicles and play alert
        military_vehicles = ["tank", "truck", "helicopter"]
        for result in results.pandas().xyxy[0]["name"]:
            if result.lower() in military_vehicles:
                play_alert_sound()  # Play alert sound

        return image
    except Exception as e:
        messagebox.showerror("Detection Error", f"Error processing image: {e}")
        return None

# Function to detect objects in a video/live feed
def detect_video(model, video_path=None, is_live=False):
    global stop_live, stop_video_flag, cap

    stop_live = False
    stop_video_flag = False

    cap = cv2.VideoCapture(0) if is_live else cv2.VideoCapture(video_path)

    if not cap.isOpened():
        messagebox.showerror("Error", "Failed to open video source.")
        return

    def update_frame():
        global stop_live, stop_video_flag, cap

        if stop_live or stop_video_flag:
            if cap and cap.isOpened():
                cap.release()
                cap = None
            clear_display()
            return

        ret, frame = cap.read()
        if not ret:
            if cap and cap.isOpened():
                cap.release()
                cap = None
            clear_display()
            return

        # Perform YOLOv5 inference
        with torch.amp.autocast('cuda'):  # Updated to avoid deprecation warning
            results = model(frame)
            frame = results.render()[0]

        # Military vehicle detection
        military_vehicles = ["tank", "truck", "helicopter"]
        for result in results.pandas().xyxy[0]["name"]:
            if result.lower() in military_vehicles:
                play_alert_sound()  # Play alert sound

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        show_frame(frame)

        root.after(33, update_frame)  # Update frame every 33ms (~30 FPS)

    threading.Thread(target=update_frame, daemon=True).start()

# Function to stop live feed
def stop_live_feed():
    global stop_live, cap
    stop_live = True
    if cap is not None:
        cap.release()
        cap = None
    clear_display()

# Function to stop video processing
def stop_video():
    global stop_video_flag, cap
    stop_video_flag = True
    if cap is not None:
        cap.release()
        cap = None
    clear_display()

# Function to update the image in the Tkinter window
def show_frame(frame):
    panel_width = 640
    panel_height = 360
    frame = cv2.resize(frame, (panel_width, panel_height))
    img = Image.fromarray(frame)
    img = ImageTk.PhotoImage(img)
    panel.config(image=img, width=panel_width, height=panel_height)
    panel.image = img

# Function to clear the display
def clear_display():
    blank_frame = np.zeros((360, 640, 3), dtype=np.uint8)
    show_frame(blank_frame)

# Function to open and process an image
def open_image():
    file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg;*.jpeg;*.png")])
    if file_path:
        image = detect_image(model, file_path)
        if image is not None:
            show_frame(image)

# Function to open and process a video
def open_video():
    file_path = filedialog.askopenfilename(filetypes=[("Video files", "*.mp4;*.avi;*.mov")])
    if file_path:
        threading.Thread(target=detect_video, args=(model, file_path, False), daemon=True).start()

# Function to start live feed (webcam)
def start_live_feed():
    threading.Thread(target=detect_video, args=(model, None, True), daemon=True).start()

# Function to exit the program
def exit_program():
    stop_live_feed()
    stop_video()
    root.quit()

# Set up Tkinter window
root = tk.Tk()
root.title("Military Object Detection")
root.geometry("1366x768")
root.config(bg="#2C2F33")

# Title label
label = tk.Label(
    root,
    text="Military Object Detection",
    font=("Arial", 28, "bold"),
    bg="#2C2F33",
    fg="#FFFFFF"
)
label.pack(pady=20)

# Frame to hold the content
content_frame = tk.Frame(root, bg="#2C2F33")
content_frame.pack()

# Panel for image/video preview
panel = tk.Label(content_frame, bg="#23272A", relief="ridge", width=90, height=25)
panel.grid(row=0, column=1, padx=20, pady=20)

# Buttons
button_frame = tk.Frame(root, bg="#2C2F33")
button_frame.pack(pady=20)

def create_modern_button(text, command):
    btn = tk.Button(
        button_frame,
        text=text,
        command=command,
        bg="#5865F2",
        fg="#FFFFFF",
        font=("Arial", 14, "bold"),
        relief="flat",
        activebackground="#4E5D94",
        activeforeground="#FFFFFF",
        width=15,
        height=2
    )
    btn.pack(side=tk.LEFT, padx=10, pady=10)
    return btn

create_modern_button("Upload Image", open_image)
create_modern_button("Upload Video", open_video)
create_modern_button("Stop Video", stop_video)
create_modern_button("Live Stream", start_live_feed)
create_modern_button("Stop Live", stop_live_feed)
create_modern_button("Exit", exit_program)

# Run Tkinter event loop
root.mainloop() 