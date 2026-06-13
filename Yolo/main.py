import threading
import cv2
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
from ultralytics import YOLO

# ================== LOAD MODEL ==================

# Dùng YOLOv8m để nhận diện tốt hơn
model = YOLO("yolov8m.pt")

# ================== BIẾN TOÀN CỤC ==================

video_path = ""
total_count = 0

# Vị trí vạch đếm (sẽ chỉnh theo video dmo.mp4)
line_position = 700

# Sai số khi xe đi qua vạch
offset = 20

# Các ID đã đếm
counted_ids = set()

# Lưu vị trí y trước đó của từng xe
track_history = {}

# ================== CHỌN VIDEO ==================


def choose_video():
    global video_path

    path = filedialog.askopenfilename(
        title="Chọn Video", filetypes=[("Video Files", "*.mp4 *.avi *.mov")]
    )

    if path:
        video_path = path
        lbl_video.config(text=video_path)


# ================== XỬ LÝ VIDEO ==================


def process_video():
    global total_count

    total_count = 0
    counted_ids.clear()
    track_history.clear()

    lbl_count.config(text="Tổng số xe: 0")

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        messagebox.showerror("Lỗi", "Không thể mở video!")
        return

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        # YOLOv8m + ByteTrack
        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=1280,
            conf=0.15,
            verbose=False,
        )

        # Vẽ vạch đếm
        cv2.line(
            frame, (0, line_position), (frame.shape[1], line_position), (255, 0, 0), 3
        )

        cv2.putText(
            frame,
            "COUNT LINE",
            (10, line_position - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 0, 0),
            2,
        )

        for r in results:
            if r.boxes.id is None:
                continue

            boxes = r.boxes.xyxy.cpu().numpy()
            classes = r.boxes.cls.cpu().numpy()
            track_ids = r.boxes.id.cpu().numpy().astype(int)

            for box, cls, track_id in zip(boxes, classes, track_ids):
                cls = int(cls)

                # Chỉ lấy xe (Car, Motorcycle, Bus, Truck)
                if cls not in [2, 3, 5, 7]:
                    continue

                x1, y1, x2, y2 = map(int, box)

                center_x = int((x1 + x2) / 2)
                center_y = int((y1 + y2) / 2)

                # Vẽ khung xe
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # Hiển thị ID
                cv2.putText(
                    frame,
                    f"ID:{track_id}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2,
                )

                # Vẽ tâm xe
                cv2.circle(frame, (center_x, center_y), 4, (0, 0, 255), -1)

                # ===== ĐẾM XE TỪ TRÊN XUỐNG =====
                previous_y = track_history.get(track_id)

                if previous_y is not None:
                    crossed = (
                        previous_y < line_position and center_y >= line_position
                    )

                    if crossed and track_id not in counted_ids:
                        counted_ids.add(track_id)
                        total_count += 1
                        lbl_count.config(text=f"Tổng số xe: {total_count}")

                # Cập nhật vị trí cũ
                track_history[track_id] = center_y

        # Hiển thị video lên Tkinter
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        img = img.resize((700, 450))
        imgtk = ImageTk.PhotoImage(img)

        video_label.imgtk = imgtk
        video_label.configure(image=imgtk)

        # Cho phép Tkinter cập nhật giao diện mượt mà từ Thread phụ
        root.update_idletasks()

    # Đưa cap.release() RA NGOÀI vòng lặp while
    cap.release()

    messagebox.showinfo("Hoàn thành", f"Tổng số xe: {total_count}")


# ================== BẮT ĐẦU ĐẾM ==================


def start_count():
    if video_path == "":
        messagebox.showwarning("Thông báo", "Vui lòng chọn video!")
        return

    threading.Thread(target=process_video, daemon=True).start()


# ================== GIAO DIỆN ==================

root = tk.Tk()
root.title("Hệ Thống Đếm Xe 1 Chiều - YOLOv8m + ByteTrack")
root.geometry("900x650")

title = tk.Label(
    root, text="HỆ THỐNG ĐẾM XE 1 CHIỀU TỪ TRÊN XUỐNG", font=("Arial", 18, "bold")
)
title.pack(pady=10)

btn_choose = tk.Button(
    root, text="Chọn Video", font=("Arial", 12), width=20, command=choose_video
)
btn_choose.pack(pady=5)

lbl_video = tk.Label(root, text="Chưa chọn video", fg="blue", wraplength=800)
lbl_video.pack()

btn_start = tk.Button(
    root,
    text="Bắt Đầu Đếm",
    font=("Arial", 12),
    width=20,
    bg="green",
    fg="white",
    command=start_count,
)
btn_start.pack(pady=10)

lbl_count = tk.Label(root, text="Tổng số xe: 0", font=("Arial", 14, "bold"))
lbl_count.pack(pady=10)

video_label = tk.Label(root)
video_label.pack()

root.mainloop()