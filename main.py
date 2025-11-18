import sys
import os

def app_dir():
    # Katalog do zapisu (ustawienia, csv, det) – obok EXE gdy spakowane.
    if getattr(sys, 'frozen', False):
        return os.path.dirname(sys.executable)
    return os.path.abspath(".")

def res_dir():
    # Katalog zasobów tylko-do-odczytu (spakowane pliki wewnątrz EXE wyodrębniane do _MEIPASS)
    return getattr(sys, '_MEIPASS', app_dir())

import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, DISABLED, NORMAL
from ultralytics import YOLO
import csv
from collections import defaultdict
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import glob
import subprocess
    # Pomocnicze okno zawsze na wierzchu dla komunikatów
def _show_msg(kind, title, text):
    try:
        top = tk.Toplevel()
        top.withdraw()
        top.attributes('-topmost', True)
        top.after(10, lambda: top.focus_force())
    except Exception:
        top = None
    try:
        if kind == 'info':
            messagebox.showinfo(title, text, parent=top)
        elif kind == 'warning':
            messagebox.showwarning(title, text, parent=top)
        elif kind == 'error':
            messagebox.showerror(title, text, parent=top)
    finally:
        if top is not None:
            try:
                top.destroy()
            except Exception:
                pass

def info(title, text):
    _show_msg('info', title, text)

def warn(title, text):
    _show_msg('warning', title, text)

def err(title, text):
    _show_msg('error', title, text)
import datetime
import json
from PIL import Image, ImageTk

SETTINGS_FILE = os.path.join(app_dir(), "settings.json")

# Dozwolone modele: 2 dla wskazówki i 1 dla skali (białe listy relatywnych ścieżek względem res_dir())
ALLOWED_POINTER_MODELS_REL = [
    r"dataset\runs\detect\train8\weights\best.pt",
    r"dataset\runs\detect\yolov8n_ds1\weights\best.pt",
]
ALLOWED_SCALE_MODELS_REL = [
    r"dataset\runs\detect\yolov8s_scale2\weights\best.pt",
]

def _first_existing_abs_from_rel(rel_list):
    for rel in rel_list:
        p = os.path.join(res_dir(), rel)
        if os.path.exists(p):
            return p
    # Jeśli żaden nie istnieje, zwróć pierwszy jako domyślny (może zostać nadpisany w opcjach)
    return os.path.join(res_dir(), rel_list[0])

# MODEL_PATH – ścieżka modelu wykrywania wskazówki (pointer)
MODEL_PATH = _first_existing_abs_from_rel(ALLOWED_POINTER_MODELS_REL)
# SCALE_MODEL_PATH – domyślna ścieżka modelu wykrywania skali
SCALE_MODEL_PATH = _first_existing_abs_from_rel(ALLOWED_SCALE_MODELS_REL)

def _scan_available_models():
    """Zwraca listę dostępnych plików best.pt (relatywnych względem katalogu aplikacji) z dataset/ i dataset1/."""
    roots = [os.path.join(res_dir(), 'dataset'), os.path.join(res_dir(), 'dataset1')]
    found = []
    for root in roots:
        if os.path.exists(root):
            pattern = os.path.join(root, 'runs', 'detect', '**', 'weights', 'best.pt')
            for p in glob.glob(pattern, recursive=True):
                try:
                    rel = os.path.relpath(p, res_dir())
                    if rel not in found:
                        found.append(rel)
                except Exception:
                    pass
    return sorted(found)

LEFT_X = 310
ZERO_X = 1120
RIGHT_X = 1820

LEFT_VAL = 7
ZERO_VAL = 0
# Zmieniono z -6 na -7 aby kalibracja była względem punktów 7, 0, -7
RIGHT_VAL = -7

SHOW_PROGRESSBAR = True

def load_settings():
    global MODEL_PATH, SCALE_MODEL_PATH, LEFT_X, ZERO_X, RIGHT_X, SHOW_PROGRESSBAR
    if os.path.exists(SETTINGS_FILE):
        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            # Wczytane ścieżki (rel) z ustawień
            rel_model_pointer = data.get("MODEL_PATH")
            rel_model_scale = data.get("SCALE_MODEL_PATH")

            # Walidacja względem białych list + fallback do pierwszego istniejącego
            if rel_model_pointer in ALLOWED_POINTER_MODELS_REL:
                MODEL_PATH = os.path.join(res_dir(), rel_model_pointer)
            else:
                MODEL_PATH = _first_existing_abs_from_rel(ALLOWED_POINTER_MODELS_REL)

            if rel_model_scale in ALLOWED_SCALE_MODELS_REL:
                SCALE_MODEL_PATH = os.path.join(res_dir(), rel_model_scale)
            else:
                SCALE_MODEL_PATH = _first_existing_abs_from_rel(ALLOWED_SCALE_MODELS_REL)

            LEFT_X = data.get("LEFT_X", LEFT_X)
            ZERO_X = data.get("ZERO_X", ZERO_X)
            RIGHT_X = data.get("RIGHT_X", RIGHT_X)
            SHOW_PROGRESSBAR = data.get("SHOW_PROGRESSBAR", SHOW_PROGRESSBAR)
        except Exception as e:
            warn("Uwaga", f"Nie udało się wczytać ustawień: {e}")

def save_settings():
    data = {
    # Zapisujemy ścieżki modeli relatywnie do katalogu zasobów
    "MODEL_PATH": os.path.relpath(MODEL_PATH, res_dir()),
    "SCALE_MODEL_PATH": os.path.relpath(SCALE_MODEL_PATH, res_dir()),
        "LEFT_X": LEFT_X,
        "ZERO_X": ZERO_X,
        "RIGHT_X": RIGHT_X,
        "SHOW_PROGRESSBAR": SHOW_PROGRESSBAR
    }
    try:
        with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        warn("Uwaga", f"Nie udało się zapisać ustawień: {e}")

def map_position_to_value(center_x):
    scale_x = [LEFT_X, ZERO_X, RIGHT_X]
    scale_val = [LEFT_VAL, ZERO_VAL, RIGHT_VAL]
    return float(np.interp(center_x, scale_x, scale_val))

def detect_scale(frame, model_scale):
    results = model_scale(frame)
    boxes = results[0].boxes.xyxy.cpu().numpy()
    if len(boxes) > 0:
        x1, y1, x2, y2 = map(int, boxes[0][:4])
        return x1, y1, x2, y2
    return None

def detect_pointer_in_roi(frame, roi_coords, model_pointer):
    x1, y1, x2, y2 = roi_coords
    roi = frame[y1:y2, x1:x2]
    results = model_pointer(roi)
    boxes = results[0].boxes.xyxy.cpu().numpy()
    detections = []
    for box in boxes:
        px1, py1, px2, py2 = map(int, box[:4])
        abs_px1, abs_py1 = px1 + x1, py1 + y1
        abs_px2, abs_py2 = px2 + x1, py2 + y1
        center_x = int((abs_px1 + abs_px2) / 2)
        mapped_value = map_position_to_value(center_x)
        detections.append((abs_px1, abs_py1, abs_px2, abs_py2, mapped_value))
    return detections

def process_video(video_path, model_scale, model_pointer, user_fps, start_sec, end_sec, progress_callback=None):
    cap = cv2.VideoCapture(video_path)
    detection_results = []
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_frame = int(start_sec * fps)
    end_frame = int(end_sec * fps)
    step = int(fps / user_fps) if user_fps < fps else 1
    frame_idx = start_frame

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frames_to_process = max(1, (end_frame - start_frame) // step)
    processed = 0
    roi_coords = None

    while frame_idx < end_frame:
        ret, frame = cap.read()
        if not ret:
            break

        if roi_coords is None:
            roi_coords = detect_scale(frame, model_scale)
            if roi_coords is None:
                err("Błąd", "Nie wykryto skali na obrazie.")
                break

        detections = detect_pointer_in_roi(frame, roi_coords, model_pointer)
        for det in detections:
            x1, y1, x2, y2, mapped_value = det
            detection_results.append((frame_idx, x1, y1, x2, y2, mapped_value))
        processed += 1
        if progress_callback:
            progress_callback(processed / frames_to_process * 100)
        frame_idx += step
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    cap.release()
    info("Sukces", "Analiza zakończona!")
    return detection_results

def save_detection_results_csv(results, save_name, fps=None, voltage="Nieznane", resistance="Nieznane"):
    csv_dir = os.path.join(app_dir(), "csv")
    os.makedirs(csv_dir, exist_ok=True)
    output_path = os.path.join(csv_dir, f"wyniki_{save_name}.csv")
    try:
        with open(output_path, mode='w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            if fps is not None:
                writer.writerow([f"#Ilosc_klatek_na_sekunde={fps}"])
            writer.writerow([f"#Napięcie={voltage}V"])
            writer.writerow([f"#Rezystancja={resistance}R"])
            # Nowa struktura nagłówka
            writer.writerow(["NR_klatki", "Czas_s", "X1", "Y1", "X2", "Y2", "Wartość_wskaźnika", "Liczba_wykrytych"])
            counts = defaultdict(int)
            for f_idx, *_ in results:
                counts[f_idx] += 1
            eff_fps = fps if fps and fps > 0 else 1
            for frame_idx, x1, y1, x2, y2, mapped_value in results:
                time_s = frame_idx / eff_fps
                writer.writerow([
                    frame_idx,
                    f"{time_s:.2f}",
                    x1, y1, x2, y2,
                    f"{mapped_value:.2f}",
                    counts[frame_idx]
                ])
        info("Sukces", f"Wyniki zapisano do pliku: {output_path}")
    except Exception as e:
        err("Błąd", f"Nie udało się zapisać wyników: {e}")

def export_video_with_boxes(input_video_path, detection_results, save_name):
    det_dir = os.path.join(app_dir(), "det")
    os.makedirs(det_dir, exist_ok=True)
    output_path = os.path.join(det_dir, f"wideo_{save_name}.mp4")
    try:
        cap = cv2.VideoCapture(input_video_path)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_dict = defaultdict(list)
        for row in detection_results:
            frame_dict[row[0]].append(row)

        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            for det in frame_dict.get(frame_idx, []):
                _, x1, y1, x2, y2, mapped_value = det
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0,255,0), 2)
                cv2.putText(frame, f"{mapped_value:.2f}", (int(x1), int(y1)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

            out.write(frame)
            frame_idx += 1

        cap.release()
        out.release()
        info("Sukces", f"Wideo zapisano do pliku: {output_path}")
    except Exception as e:
        err("Błąd", f"Nie udało się wyeksportować wideo: {e}")

def select_video():
    global MODEL_PATH, SCALE_MODEL_PATH, SHOW_PROGRESSBAR
    video_path = filedialog.askopenfilename(
        filetypes=[
            ("Wideo", "*.mp4 *.avi *.mov *.mkv *.wmv"),
            ("MP4", "*.mp4"),
            ("AVI", "*.avi"),
            ("MOV", "*.mov"),
            ("MKV", "*.mkv"),
            ("WMV", "*.wmv"),
            ("Wszystkie pliki", "*.*")
        ]
    )
    if not video_path:
        return

    if not os.path.exists(MODEL_PATH):
        err("Błąd", f"Nie znaleziono modelu wskaźnika: {MODEL_PATH}")
        return
    if not os.path.exists(SCALE_MODEL_PATH):
        err("Błąd", f"Nie znaleziono modelu skali: {SCALE_MODEL_PATH}")
        return
    model_pointer = YOLO(MODEL_PATH)
    model_scale = YOLO(SCALE_MODEL_PATH)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0
    cap.release()

    param_win = tk.Toplevel()
    param_win.title("Parametry analizy")
    param_win.geometry("400x400")
    # Ustaw okno na wierzchu, modalne i wycentrowane
    try:
        param_win.attributes('-topmost', True)
    except Exception:
        pass
    param_win.update_idletasks()
    try:
        sw = param_win.winfo_screenwidth()
        sh = param_win.winfo_screenheight()
        ww = 400
        wh = 400
        x = (sw // 2) - (ww // 2)
        y = (sh // 2) - (wh // 2)
        param_win.geometry(f"{ww}x{wh}+{x}+{y}")
    except Exception:
        pass
    param_win.grab_set()

    ttk.Label(param_win, text=f"Ilość pomiarów na sekundę (max {int(fps)}):").pack(pady=5)
    entry_fps = ttk.Entry(param_win)
    entry_fps.insert(0, str(int(fps)))
    entry_fps.pack()

    ttk.Label(param_win, text="Sekunda rozpoczęcia (min 0):").pack(pady=5)
    entry_start = ttk.Entry(param_win)
    entry_start.insert(0, "0")
    entry_start.pack()

    ttk.Label(param_win, text=f"Sekunda zakończenia (max {int(duration)}):").pack(pady=5)
    entry_end = ttk.Entry(param_win)
    entry_end.insert(0, str(int(duration)))
    entry_end.pack()

    style = ttk.Style(param_win)
    style.theme_use("clam")
    style.configure("Dynamic.Horizontal.TProgressbar", troughcolor="#f0f0f0", background="#ff3333")

    if SHOW_PROGRESSBAR:
        progress = ttk.Progressbar(param_win, mode="determinate", maximum=100, style="Dynamic.Horizontal.TProgressbar")
        progress.pack(pady=10, fill="x", padx=20)
        progress["value"] = 0

        def update_progress(val):
            progress["value"] = val
            if val < 50:
                r, g, b = 255, int(51 + 4.08*val), 51
            else:
                r, g, b = int(255 - 4.08*(val-50)), 255, 51
            color = f'#{r:02x}{g:02x}{b:02x}'
            style.configure("Dynamic.Horizontal.TProgressbar", background=color)
            progress.configure(style="Dynamic.Horizontal.TProgressbar")
            param_win.update_idletasks()
    else:
        def update_progress(val):
            pass

    def start_analysis():
        try:
            user_fps = int(entry_fps.get())
            user_fps = min(max(user_fps, 1), int(fps))
            start_sec = float(entry_start.get())
            end_sec = float(entry_end.get())
            if start_sec < 0 or end_sec > duration or end_sec - start_sec <= 1:
                err("Błąd", "Zakres czasu nieprawidłowy (koniec > początek + 1, początek >= 0, koniec <= długość nagrania).")
                return
            # Zablokuj przycisk, żeby uniknąć podwójnego uruchomienia
            try:
                start_btn.config(state=DISABLED, text="Analiza w toku...")
            except Exception:
                pass
            if SHOW_PROGRESSBAR:
                progress["value"] = 0
                style.configure("Dynamic.Horizontal.TProgressbar", background="#ff3333")
                progress.configure(style="Dynamic.Horizontal.TProgressbar")
                param_win.update_idletasks()
            detection_results = process_video(
                video_path, model_scale, model_pointer, user_fps, start_sec, end_sec, progress_callback=update_progress
            )
            if not detection_results:
                # Odblokuj jeśli analiza nic nie zwróciła
                try:
                    start_btn.config(state=NORMAL, text="Rozpocznij analizę")
                except Exception:
                    pass
                return

            def save_all():
                name_win = tk.Toplevel()
                name_win.title("Nazwa zapisu")
                try:
                    name_win.attributes('-topmost', True)
                except Exception:
                    pass
                name_win.update_idletasks()
                try:
                    sw = name_win.winfo_screenwidth()
                    sh = name_win.winfo_screenheight()
                    ww = 380
                    wh = 340
                    x = (sw // 2) - (ww // 2)
                    y = (sh // 2) - (wh // 2)
                    name_win.geometry(f"{ww}x{wh}+{x}+{y}")
                except Exception:
                    pass
                try:
                    name_win.grab_set()
                except Exception:
                    pass
                ttk.Label(name_win, text="Podaj nazwę zapisu:").pack(pady=5)
                entry = ttk.Entry(name_win)
                entry.pack(pady=5)
                entry.focus_set()

                ttk.Label(name_win, text="Podaj napięcie [V]:").pack(pady=5)
                entry_voltage = ttk.Entry(name_win)
                entry_voltage.pack(pady=5)

                ttk.Label(name_win, text="Podaj rezystancję [R]:").pack(pady=5)
                entry_resistance = ttk.Entry(name_win)
                entry_resistance.pack(pady=5)

                def do_save():
                    # Zapobiegaj wielokrotnym kliknięciom
                    if save_btn['state'] == DISABLED:
                        return
                    save_btn.config(state=DISABLED, text="Zapisywanie...")
                    name_win.update_idletasks()
                    save_name = entry.get().strip()
                    if not save_name:
                        save_name = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                    voltage = entry_voltage.get().strip() or "Nieznane"
                    resistance = entry_resistance.get().strip() or "Nieznane"
                    try:
                        save_detection_results_csv(detection_results, save_name, user_fps, voltage, resistance)
                        export_video_with_boxes(video_path, detection_results, save_name)
                        save_btn.config(text="Zapisano")
                        name_win.after(600, name_win.destroy)
                    except Exception as e:
                        err("Błąd", f"Nie udało się zapisać: {e}")
                        save_btn.config(state=NORMAL, text="Zapisz")

                save_btn = ttk.Button(name_win, text="Zapisz", command=do_save)
                save_btn.pack(pady=10)

            result_window = tk.Toplevel()
            result_window.title("Zapis wyników")
            try:
                result_window.attributes('-topmost', True)
            except Exception:
                pass
            result_window.update_idletasks()
            try:
                sw = result_window.winfo_screenwidth()
                sh = result_window.winfo_screenheight()
                ww = 340
                wh = 180
                x = (sw // 2) - (ww // 2)
                y = (sh // 2) - (wh // 2)
                result_window.geometry(f"{ww}x{wh}+{x}+{y}")
            except Exception:
                pass
            try:
                result_window.grab_set()
            except Exception:
                pass
            ttk.Label(result_window, text="Kliknij, aby zapisać CSV i wideo z detekcją:").pack(pady=10)
            ttk.Button(result_window, text="Zapisz wyniki", command=save_all).pack(pady=10)
        except Exception as e:
            err("Błąd", f"Nieprawidłowe dane wejściowe: {e}")

    start_btn = ttk.Button(param_win, text="Rozpocznij analizę", command=start_analysis)
    start_btn.pack(pady=15)

def open_options_window():
    global LEFT_X, ZERO_X, RIGHT_X, MODEL_PATH, SCALE_MODEL_PATH, SHOW_PROGRESSBAR

    # Wczytaj poprzednią konfigurację (jeśli istnieje) dla opcji wykresu
    old_config = {}
    if os.path.exists(SETTINGS_FILE):
        try:
            with open(SETTINGS_FILE, 'r', encoding='utf-8') as f:
                old_config = json.load(f)
        except Exception:
            old_config = {}

    options_win = tk.Toplevel()
    options_win.title("Opcje")
    options_win.geometry("460x600")
    # Tylko centrowanie – bez topmost i grab, żeby nie blokować okna pobierania punktów.
    options_win.update_idletasks()
    try:
        sw = options_win.winfo_screenwidth()
        sh = options_win.winfo_screenheight()
        ww = 460
        wh = 600
        x = (sw // 2) - (ww // 2)
        y = (sh // 2) - (wh // 2)
        options_win.geometry(f"{ww}x{wh}+{x}+{y}")
    except Exception:
        pass

    ttk.Label(options_win, text="Ustaw wartość px dla punktu:").pack(pady=(10, 2))

    frame_points = ttk.Frame(options_win)
    frame_points.pack(pady=2)

    ttk.Label(frame_points, text="7:").grid(row=0, column=0, sticky="e")
    entry_left_x = ttk.Entry(frame_points, width=7)
    entry_left_x.insert(0, str(LEFT_X))
    entry_left_x.grid(row=0, column=1, padx=(0, 10))

    ttk.Label(frame_points, text="0:").grid(row=0, column=2, sticky="e")
    entry_zero_x = ttk.Entry(frame_points, width=7)
    entry_zero_x.insert(0, str(ZERO_X))
    entry_zero_x.grid(row=0, column=3, padx=(0, 10))

    ttk.Label(frame_points, text="-7:").grid(row=0, column=4, sticky="e")
    entry_right_x = ttk.Entry(frame_points, width=7)
    entry_right_x.insert(0, str(RIGHT_X))
    entry_right_x.grid(row=0, column=5)

    ttk.Button(options_win, text="Wyznacz punkty z wideo", command=lambda: set_points_from_video(entry_left_x, entry_zero_x, entry_right_x)).pack(pady=10)

    # Sekcja wyboru modeli
    ttk.Label(options_win, text="Modele YOLO:").pack(pady=(10, 2))

    # Białe listy (rel) i obecny wybór
    allowed_pointer = ALLOWED_POINTER_MODELS_REL
    allowed_scale = ALLOWED_SCALE_MODELS_REL

    pointer_var = tk.StringVar()
    scale_var = tk.StringVar()

    rel_pointer = os.path.relpath(MODEL_PATH, res_dir())
    if rel_pointer not in allowed_pointer:
        rel_pointer = allowed_pointer[0]
    rel_scale = os.path.relpath(SCALE_MODEL_PATH, res_dir())
    if rel_scale not in allowed_scale:
        rel_scale = allowed_scale[0]

    pointer_var.set(rel_pointer)
    scale_var.set(rel_scale)

    frame_models = ttk.Frame(options_win)
    frame_models.pack(pady=4, fill="x")
    ttk.Label(frame_models, text="Wskaźnik:").grid(row=0, column=0, sticky="e", padx=5, pady=2)
    ttk.Combobox(frame_models, textvariable=pointer_var, values=allowed_pointer, state="readonly", width=55).grid(row=0, column=1, pady=2)
    ttk.Label(frame_models, text="Skala:").grid(row=1, column=0, sticky="e", padx=5, pady=2)
    ttk.Combobox(frame_models, textvariable=scale_var, values=allowed_scale, state="readonly", width=55).grid(row=1, column=1, pady=2)

    show_progress_var = tk.BooleanVar(value=SHOW_PROGRESSBAR)
    ttk.Checkbutton(options_win, text="Pokaż pasek postępu podczas analizy", variable=show_progress_var).pack(pady=(10, 2))

    ttk.Label(options_win, text="Opcje wykresu:").pack(pady=(10, 2))
    frame_plot_opts = ttk.Frame(options_win)
    frame_plot_opts.pack(pady=2)

    show_zeros_var = tk.BooleanVar(value=old_config.get("SHOW_ZEROS", True))
    show_avg_var = tk.BooleanVar(value=old_config.get("SHOW_AVG", True))
    show_plusminus_var = tk.BooleanVar(value=old_config.get("SHOW_PLUSMINUS", True))
    show_zero_count_var = tk.BooleanVar(value=old_config.get("SHOW_ZERO_COUNT", True))
    show_zero_intervals_var = tk.BooleanVar(value=old_config.get("SHOW_ZERO_INTERVALS", True))

    ttk.Checkbutton(frame_plot_opts, text="Wyświetl miejsca zerowe", variable=show_zeros_var).pack(anchor="center", pady=2)
    ttk.Checkbutton(frame_plot_opts, text="Średnia wartość wskaźnika", variable=show_avg_var).pack(anchor="center", pady=2)
    ttk.Checkbutton(frame_plot_opts, text="Czas na plusie i minusie", variable=show_plusminus_var).pack(anchor="center", pady=2)
    ttk.Checkbutton(frame_plot_opts, text="Liczba przejść przez zero", variable=show_zero_count_var).pack(anchor="center", pady=2)
    ttk.Checkbutton(frame_plot_opts, text="Czas pomiędzy przejściami", variable=show_zero_intervals_var).pack(anchor="center", pady=2)

    def save_options():
        global LEFT_X, ZERO_X, RIGHT_X, MODEL_PATH, SCALE_MODEL_PATH, SHOW_PROGRESSBAR
        new_config = {
            "LEFT_X": int(entry_left_x.get()),
            "ZERO_X": int(entry_zero_x.get()),
            "RIGHT_X": int(entry_right_x.get()),
            "MODEL_PATH": pointer_var.get(),
            "SCALE_MODEL_PATH": scale_var.get(),
            "SHOW_PROGRESSBAR": show_progress_var.get(),
            "SHOW_ZEROS": show_zeros_var.get(),
            "SHOW_AVG": show_avg_var.get(),
            "SHOW_PLUSMINUS": show_plusminus_var.get(),
            "SHOW_ZERO_COUNT": show_zero_count_var.get(),
            "SHOW_ZERO_INTERVALS": show_zero_intervals_var.get()
        }

        changes = []
        for key, new_val in new_config.items():
            if old_config.get(key) != new_val:
                changes.append(f"{key}: {old_config.get(key)} → {new_val}")

        with open(SETTINGS_FILE, 'w', encoding='utf-8') as f:
            json.dump(new_config, f, indent=2)

        LEFT_X = new_config["LEFT_X"]
        ZERO_X = new_config["ZERO_X"]
        RIGHT_X = new_config["RIGHT_X"]
        # Modele trzymamy w katalogu zasobów; dopilnujmy, że wybór jest z białej listy
        sel_pointer_rel = new_config["MODEL_PATH"]
        sel_scale_rel = new_config["SCALE_MODEL_PATH"]
        if sel_pointer_rel not in ALLOWED_POINTER_MODELS_REL:
            sel_pointer_rel = ALLOWED_POINTER_MODELS_REL[0]
        if sel_scale_rel not in ALLOWED_SCALE_MODELS_REL:
            sel_scale_rel = ALLOWED_SCALE_MODELS_REL[0]
        MODEL_PATH = os.path.join(res_dir(), sel_pointer_rel)
        SCALE_MODEL_PATH = os.path.join(res_dir(), sel_scale_rel)
        SHOW_PROGRESSBAR = new_config["SHOW_PROGRESSBAR"]

        if changes:
            info("Zapisano zmiany", "Zmieniono:\n" + "\n".join(changes))
        else:
            info("Zapisano", "Brak zmian w konfiguracji.")
        options_win.destroy()

    ttk.Button(options_win, text="Zapisz", command=save_options).pack(pady=15)

def set_points_from_video(entry_left_x, entry_zero_x, entry_right_x, parent=None):
    video_path = filedialog.askopenfilename(
        title="Wybierz plik wideo do wyznaczenia punktów",
        filetypes=[
            ("Wideo", "*.mp4 *.avi *.mov *.mkv *.wmv"),
            ("Wszystkie pliki", "*.*")
        ]
    )
    if not video_path:
        return

    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        err("Błąd", "Nie udało się wczytać klatki z wideo.")
        return

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(frame_rgb)
    orig_w, orig_h = img_pil.width, img_pil.height
    # Domyślne skalowanie 1:1 – jeśli obraz zbyt duży względem ekranu, przeskalujemy zachowując factor.
    scale_factor = 1.0
    img_tk = ImageTk.PhotoImage(img_pil)

    img_win = tk.Toplevel(parent if parent else None)
    img_win.title("Kliknij w punkty na obrazie")
    canvas = tk.Canvas(img_win, width=img_pil.width, height=img_pil.height)
    canvas.pack()
    canvas_img = canvas.create_image(0, 0, anchor="nw", image=img_tk)
    # Zachowaj referencję aby PhotoImage nie został odśmiecony
    canvas.image = img_tk
    # Wycentruj okno z obrazem (bez grab_set – użytkownik może wrócić do opcji)
    img_win.update_idletasks()
    try:
        sw = img_win.winfo_screenwidth()
        sh = img_win.winfo_screenheight()
        ww = img_pil.width
        wh = img_pil.height
        maxw = int(sw * 0.9)
        maxh = int(sh * 0.9)
        if ww > maxw or wh > maxh:
            scale_factor = min(maxw / ww, maxh / wh)
            new_w = int(ww * scale_factor)
            new_h = int(wh * scale_factor)
            try:
                resized = img_pil.resize((new_w, new_h), Image.LANCZOS)
                img_tk_resized = ImageTk.PhotoImage(resized)
                canvas.config(width=new_w, height=new_h)
                canvas.itemconfig(canvas_img, image=img_tk_resized)
                canvas.image = img_tk_resized
                ww, wh = new_w, new_h
            except Exception:
                scale_factor = 1.0
        x = (sw // 2) - (ww // 2)
        y = (sh // 2) - (wh // 2)
        img_win.geometry(f"{ww}x{wh}+{x}+{y}")
        try:
            img_win.deiconify()
            # Opcjonalnie pełny ekran można włączyć poniższą linią (zakomentowane):
            # img_win.state('zoomed')
        except Exception:
            pass
    except Exception:
        scale_factor = 1.0
    img_win.focus_force()

    # Informacja o skali jeśli obraz został zmniejszony
    if scale_factor != 1.0:
        info_label = ttk.Label(img_win, text=f"Skalowanie podglądu: {scale_factor:.3f} (wartości px zapisywane w oryginalnej szerokości {orig_w}px)")
        info_label.pack(fill="x", pady=4)

    points = []
    labels = ["punkt 7", "punkt 0", "punkt -7"]

    def on_canvas_click(event):
        if len(points) < 3:
            disp_x = event.x
            # Przeliczenie na oryginalny piksel (bez utraty dokładności) przy skalowaniu
            orig_x_val = int(round(disp_x / scale_factor)) if 'scale_factor' in locals() and scale_factor != 1.0 else disp_x
            # Ogranicz do zakresu oryginalnej szerokości
            if orig_x_val < 0:
                orig_x_val = 0
            if orig_x_val > orig_w - 1:
                orig_x_val = orig_w - 1
            points.append(orig_x_val)
            # Rysowanie markerów w przestrzeni wyświetlanej (display x)
            canvas.create_oval(disp_x-5, event.y-5, disp_x+5, event.y+5, fill="red")
            canvas.create_text(disp_x+15, event.y, text=labels[len(points)-1], fill="red", anchor="w", font=("Arial", 12, "bold"))
        if len(points) == 3:
            # Wartości w oryginalnych pikselach
            entry_left_x.delete(0, tk.END)
            entry_left_x.insert(0, str(points[0]))
            entry_zero_x.delete(0, tk.END)
            entry_zero_x.insert(0, str(points[1]))
            entry_right_x.delete(0, tk.END)
            entry_right_x.insert(0, str(points[2]))
            img_win.destroy()

    canvas.bind("<Button-1>", on_canvas_click)
    # Nie wywołujemy drugiego mainloop – główny loop już działa.

def show_results_table():
    csv_files = glob.glob(os.path.join(app_dir(), "csv", "wyniki_*.csv"))
    if not csv_files:
        info("Brak wyników", "Brak zapisanych wyników w folderze csv.")
        return

    results = []
    for csv_path in csv_files:
        base = os.path.splitext(os.path.basename(csv_path))[0]
        save_name = base.replace("wyniki_", "")
        video_path = os.path.join(app_dir(), "det", f"wideo_{save_name}.mp4")
        if not os.path.exists(video_path):
            video_path = None
        ctime = os.path.getctime(csv_path)
        data_str = datetime.datetime.fromtimestamp(ctime).strftime("%Y-%m-%d %H:%M:%S")
        voltage, resistance = "Nieznane", "Nieznane"
        with open(csv_path, encoding='utf-8') as f:
            for _ in range(3):
                line = f.readline()
                if line.startswith("#Napięcie="):
                    voltage = line.strip().replace("#Napięcie=", "")
                if line.startswith("#Rezystancja="):
                    resistance = line.strip().replace("#Rezystancja=", "")
        results.append((save_name, data_str, ctime, csv_path, video_path, voltage, resistance))

    results.sort(key=lambda x: x[2], reverse=True)

    table_win = tk.Toplevel()
    table_win.title("Lista wyników")
    table_win.geometry("1200x600") 

    table_win.grid_rowconfigure(0, weight=1)
    table_win.grid_columnconfigure(0, weight=1)

    frame = ttk.Frame(table_win)
    frame.grid(row=0, column=0, sticky="nsew")
    frame.grid_rowconfigure(0, weight=1)
    frame.grid_columnconfigure(0, weight=1)

    columns = ("Nazwa", "Data", "Napięcie [V]", "Rezystancja [Ω]", "Wykres", "Nagranie", "Usuń")
    tree = ttk.Treeview(frame, columns=columns, show="headings")
    for col in columns:
        tree.heading(col, text=col)
        if col in ("Nazwa", "Data"):
            tree.column(col, width=200, anchor="center")
        elif col in ("Napięcie [V]", "Rezystancja [Ω]"):
            tree.column(col, width=130, anchor="center")
        else:
            tree.column(col, width=110, anchor="center")
    vsb = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
    tree.configure(yscroll=vsb.set)
    tree.grid(row=0, column=0, sticky="nsew")
    vsb.grid(row=0, column=1, sticky="ns")

    for save_name, data_str, _, csv_path, video_path, voltage, resistance in results:
        tree.insert("", "end", values=(save_name, data_str, voltage, resistance, "Wykres", "Nagranie" if video_path else "-", "Usuń"), tags=(csv_path, video_path if video_path else ""))

    def on_tree_click(event):
        item = tree.identify_row(event.y)
        col = tree.identify_column(event.x)
        if not item or not col:
            return
        values = tree.item(item, "values")
        tags = tree.item(item, "tags")
        col_num = int(col.replace("#", ""))
        csv_path = tags[0]
        video_path = tags[1] if len(tags) > 1 else None
        if col_num == 5:  
            show_plot_from_csv_path(csv_path)
        elif col_num == 6 and values[5] != "-":  
            play_video_with_detections_path(video_path, csv_path)
        elif col_num == 7:  
            delete_results(csv_path, video_path, table_win)
    tree.bind("<Button-1>", on_tree_click)

def show_plot_from_csv_path(csv_path):
    plot_opts = {
        "SHOW_ZEROS": True,
        "SHOW_AVG": True,
        "SHOW_PLUSMINUS": True,
        "SHOW_ZERO_COUNT": True,
        "SHOW_ZERO_INTERVALS": True
    }
    if os.path.exists(SETTINGS_FILE):
        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            for k in plot_opts:
                plot_opts[k] = loaded.get(k, plot_opts[k])
        except Exception:
            pass

    frames, values, times = [], [], []
    fps = 30
    with open(csv_path, newline='', encoding='utf-8') as f:
        meta = []
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            if line.startswith('#'):
                meta.append(line.strip())
            else:
                f.seek(pos)
                break
        for m in meta:
            if m.startswith('#Ilosc_klatek_na_sekunde='):
                try: fps = float(m.split('=',1)[1])
                except: pass
            elif m.startswith('#FPS='):
                try: fps = float(m.split('=',1)[1])
                except: pass
        header = f.readline()
        fieldnames = header.strip().split(',')
        reader = csv.DictReader(f, fieldnames=fieldnames)
        frame_key = 'NR_klatki' if 'NR_klatki' in fieldnames else 'Frame'
        value_key = next((k for k in ['Wartość_wskaźnika','Wartosc_wskaznika','Mapped_Value'] if k in fieldnames), None)
        time_key = 'Czas_s' if 'Czas_s' in fieldnames else None
        for row in reader:
            if row.get(frame_key) == frame_key:
                continue
            try:
                fr = int(float(row[frame_key]))
                frames.append(fr)
                if time_key and row.get(time_key):
                    try: times.append(float(row[time_key]))
                    except: times.append(fr / fps)
                else:
                    times.append(fr / fps)
                if value_key and row.get(value_key) not in (None,''):
                    values.append(float(row[value_key]))
                else:
                    values.append(0.0)
            except:
                continue

    zero_crossings = []
    for i in range(1, len(values)):
        if values[i-1] * values[i] < 0:
            t1, t2 = times[i-1], times[i]
            v1, v2 = values[i-1], values[i]
            frac = abs(v1) / (abs(v1) + abs(v2))
            zero_time = t1 + frac * (t2 - t1)
            zero_crossings.append(zero_time)

    avg_val = np.mean(values) if values else 0
    plus_time = sum((t2-t1) for t1, t2, v in zip(times[:-1], times[1:], values[:-1]) if v > 0)
    minus_time = sum((t2-t1) for t1, t2, v in zip(times[:-1], times[1:], values[:-1]) if v < 0)
    zero_count = len(zero_crossings)

    zero_intervals = []
    if len(zero_crossings) > 1:
        zero_intervals = [zero_crossings[i+1] - zero_crossings[i] for i in range(len(zero_crossings)-1)]

    stat_lines = []
    if plot_opts.get("SHOW_AVG", True):
        stat_lines.append(f"Średnia: {avg_val:.2f}")
    if plot_opts.get("SHOW_PLUSMINUS", True):
        stat_lines.append(f"Czas na plusie: {plus_time:.2f} s")
        stat_lines.append(f"Czas na minusie: {minus_time:.2f} s")
    if plot_opts.get("SHOW_ZERO_COUNT", True):
        stat_lines.append(f"Liczba przejść przez zero: {zero_count}")
    if plot_opts.get("SHOW_ZERO_INTERVALS", True) and zero_intervals:
        stat_lines.append("Czasy między zerami:")
        stat_lines += [f"{zi:.2f} s" for zi in zero_intervals]

    fig, ax = plt.subplots(figsize=(10,5))
    line, = ax.plot(times, values, marker='o', label="Wartość wskaźnika")
    ax.axhline(0, color='gray', linestyle='--', label="Poziom 0")

    if plot_opts["SHOW_ZEROS"]:
        for zero_time in zero_crossings:
            ax.axvline(zero_time, color='red', linestyle=':', alpha=0.7)

    ax.set_xlabel("Czas [s]")
    ax.set_ylabel("Wartość wskaźnika")
    ax.set_title("Wartość wskaźnika w czasie")
    ax.grid()
    ax.legend()
    fig.tight_layout()

    if stat_lines:
        ax.text(
            0.98, 0.02,
            "\n".join(stat_lines),
            transform=ax.transAxes,
            fontsize=11,
            color='blue',
            ha='right',
            va='bottom',
            bbox=dict(facecolor='white', alpha=0.7, edgecolor='gray')
        )

    annot = ax.annotate("", xy=(0,0), xytext=(20,20), textcoords="offset points",
                        bbox=dict(boxstyle="round", fc="w"),
                        arrowprops=dict(arrowstyle="->"))
    annot.set_visible(False)

    selected_points = []
    line_artist = None
    text_artist = None

    def on_motion(event):
        if event.inaxes == ax:
            cont, ind = line.contains(event)
            if cont:
                idx = ind["ind"][0]
                annot.xy = (times[idx], values[idx])
                text = f"Czas: {times[idx]:.2f}s\nWartość: {values[idx]:.2f}"
                annot.set_text(text)
                annot.set_visible(True)
                fig.canvas.draw_idle()
            else:
                annot.set_visible(False)
                fig.canvas.draw_idle()

    def on_click(event):
        nonlocal line_artist, text_artist
        if event.inaxes == ax:
            cont, ind = line.contains(event)
            if cont:
                idx = ind["ind"][0]
                selected_points.append((times[idx], values[idx]))
                if len(selected_points) == 2:
                    if line_artist is not None:
                        line_artist.remove()
                        line_artist = None
                    if text_artist is not None:
                        text_artist.remove()
                        text_artist = None
                    x0, y0 = selected_points[0]
                    x1, y1 = selected_points[1]
                    line_artist, = ax.plot([x0, x1], [y0, y1], 'r--')
                    dt = abs(x1 - x0)
                    dy = abs(y1 - y0)
                    text_artist = ax.text(
                        (x0 + x1) / 2, (y0 + y1) / 2,
                        f"Δt: {dt:.2f} s\nΔy: {dy:.2f}",
                        color="red", fontsize=12,
                        bbox=dict(facecolor='white', alpha=0.7, edgecolor='red')
                    )
                    fig.canvas.draw_idle()
                    selected_points.clear()

    fig.canvas.mpl_connect("motion_notify_event", on_motion)
    fig.canvas.mpl_connect("button_press_event", on_click)

    plt.show()

def play_video_with_detections_path(video_path, csv_path):
    if not video_path or not os.path.exists(video_path):
        err("Błąd", "Nie znaleziono pliku wideo.")
        return
    if not csv_path or not os.path.exists(csv_path):
        err("Błąd", "Nie znaleziono pliku CSV.")
        return

    detections = defaultdict(list)
    with open(csv_path, newline='', encoding='utf-8') as f:
        # skip metadata
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            if not line.startswith('#'):
                f.seek(pos)
                break
        header = f.readline()
        fieldnames = header.strip().split(',')
        reader = csv.DictReader(f, fieldnames=fieldnames)
        frame_key = 'NR_klatki' if 'NR_klatki' in fieldnames else 'Frame'
        value_key = next((k for k in ['Wartość_wskaźnika','Wartosc_wskaznika','Mapped_Value'] if k in fieldnames), None)
        for row in reader:
            if row.get(frame_key) == frame_key:
                continue
            try:
                frame_idx = int(float(row[frame_key]))
                x1 = int(float(row['X1']))
                y1 = int(float(row['Y1']))
                x2 = int(float(row['X2']))
                y2 = int(float(row['Y2']))
                mapped_value = float(row[value_key]) if value_key and row.get(value_key) else 0.0
                detections[frame_idx].append((x1, y1, x2, y2, mapped_value))
            except:
                continue

    cap = cv2.VideoCapture(video_path)
    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        for x1, y1, x2, y2, mapped_value in detections.get(frame_idx, []):
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.putText(frame, f"{mapped_value:.2f}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        cv2.imshow("Wideo z detekcjami", frame)
        if cv2.waitKey(30) & 0xFF == 27:
            break
        frame_idx += 1
    cap.release()
    cv2.destroyAllWindows()

def delete_results(csv_path, video_path, win):
    if messagebox.askyesno("Usuń wyniki", "Czy na pewno chcesz usunąć te wyniki?"):
        try:
            if os.path.exists(csv_path):
                os.remove(csv_path)
            if video_path and os.path.exists(video_path):
                os.remove(video_path)
            win.destroy()
            show_results_table()
        except Exception as e:
            err("Błąd", f"Nie udało się usunąć plików: {e}")

def show_about():
    info("O programie", "Zbieranie Odczytów Galwanometru\nAutor: Robert Kaleta\n2025")

def open_help_window():
    """Wyświetla okno z krokami pomocy zamiast PDF."""
    try:
        # Jeśli już istnieje - podnieś
        for w in tk._default_root.winfo_children():  # type: ignore
            if isinstance(w, tk.Toplevel) and w.title() == "Pomoc - Instrukcja":
                w.lift()
                return
    except Exception:
        pass
    win = tk.Toplevel()
    win.title("Pomoc - Instrukcja")
    win.geometry("700x520")
    # Nie ustawiamy grab_set aby okno nie blokowało pracy w głównym oknie.
    # Pozostawiamy możliwość ustawienia 'always on top' przez użytkownika.
    try:
        win.transient(tk._default_root)  # type: ignore
    except Exception:
        pass
    frame = ttk.Frame(win)
    frame.pack(fill="both", expand=True, padx=10, pady=10)
    txt = tk.Text(frame, wrap="word", font=("Arial", 11))
    txt.pack(fill="both", expand=True, side="left")
    scroll = ttk.Scrollbar(frame, orient="vertical", command=txt.yview)
    scroll.pack(fill="y", side="right")
    txt.configure(yscrollcommand=scroll.set)
    help_lines = [
        "1. Kalibracja skali:",
        "   a) Wejdź w menu 'Opcje' → 'Wyznacz punkty z wideo'.",
        "   b) Wybierz plik wideo, z którego chcesz pobrać klatkę do kalibracji.",
        "   c) Na wyświetlonej klatce kliknij kolejno punkty: 7, 0, -7.",
        "   d) Zapisz zmiany przyciskiem 'Zapisz' / zamknij okno kalibracji.",
        "",
        "2. Rozpoczęcie analizy:",
        "   a) W głównym oknie naciśnij 'Wybierz plik MP4' i wskaż plik do analizy.",
        "   b) Ustaw parametry (FPS docelowy, zakres czasu) jeśli potrzebne.",
        "   c) Kliknij 'Rozpocznij analizę'.",
        "   d) Poczekaj na komunikat o zakończeniu i potwierdź 'OK'.",
        "",
        "3. Zapis wyników:",
        "   a) W oknie zapisu wpisz nazwę zapisu oraz (opcjonalnie) napięcie i rezystancję.",
        "   b) Naciśnij 'Zapisz wynik'.",
        "   c) Potwierdź komunikaty o zapisaniu pliku CSV i wideo (OK).",
        "   d) Zamknij okno zapisu oraz ewentualne okno parametrów analizy.",
        "",
        "4. Przegląd wyników:",
        "   a) Wróć do głównego okna i naciśnij 'Wczytaj wyniki' lub użyj menu 'Wyniki'.",
        "   b) Znajdź wiersz z Twoim zapisem w tabeli.",
        "   c) Otwórz 'Wykres' aby zobaczyć przebieg – możesz kliknąć dwa punkty aby zmierzyć Δt.",
        "   d) Otwórz 'Nagranie' aby zobaczyć wideo z detekcjami.",
        "   e) Możesz usunąć wybrany wynik (przycisk 'Usuń').",
        "",
        "Autor: Robert Kaleta (2025)"
    ]
    txt.insert("1.0", "\n".join(help_lines))
    txt.configure(state="disabled")
    btn_frame = ttk.Frame(win)
    btn_frame.pack(fill="x", pady=5)
    # Przełącznik zawsze na wierzchu
    top_var = tk.IntVar(value=0)
    def toggle_top():
        try:
            win.attributes("-topmost", bool(top_var.get()))
        except Exception:
            pass
    chk = ttk.Checkbutton(btn_frame, text="Zawsze na wierzchu", variable=top_var, command=toggle_top)
    chk.pack(side="left")
    ttk.Button(btn_frame, text="Zamknij", command=win.destroy).pack(side="right")

def _generate_manual_pdf(pdf_path: str):
    """Generuje prosty PDF z instrukcją (minimalny własny writer – brak zależności)."""
    lines = [
        "1. Kalibracja skali:",
        "   a) Wejdź w menu 'Opcje' → 'Wyznacz punkty z wideo'.",
        "   b) Wybierz plik wideo, z którego chcesz pobrać klatkę do kalibracji.",
        "   c) Na wyświetlonej klatce kliknij kolejno punkty: 7, 0, -7.",
        "   d) Zapisz zmiany przyciskiem 'Zapisz' / zamknij okno kalibracji.",
        "",
        "2. Rozpoczęcie analizy:",
        "   a) W głównym oknie naciśnij 'Wybierz plik MP4' i wskaż plik do analizy.",
        "   b) Ustaw parametry (FPS docelowy, zakres czasu) jeśli potrzebne.",
        "   c) Kliknij 'Rozpocznij analizę'.",
        "   d) Poczekaj na komunikat o zakończeniu i potwierdź 'OK'.",
        "",
        "3. Zapis wyników:",
        "   a) W oknie zapisu wpisz nazwę zapisu oraz (opcjonalnie) napięcie i rezystancję.",
        "   b) Naciśnij 'Zapisz wynik'.",
        "   c) Potwierdź komunikaty o zapisaniu pliku CSV i wideo (OK).",
        "   d) Zamknij okno zapisu oraz ewentualne okno parametrów analizy.",
        "",
        "4. Przegląd wyników:",
        "   a) Wróć do głównego okna i naciśnij 'Wczytaj wyniki' lub użyj menu 'Wyniki'.",
        "   b) Znajdź wiersz z Twoim zapisem w tabeli.",
        "   c) Otwórz 'Wykres' aby zobaczyć przebieg – możesz kliknąć dwa punkty aby zmierzyć Δt.",
        "   d) Otwórz 'Nagranie' aby zobaczyć wideo z detekcjami.",
        "   e) Możesz usunąć wybrany wynik (przycisk 'Usuń').",
        "",
        "Autor: Robert Kaleta (2025)"
    ]
    # Prostota: 1 strona A4, font Helvetica
    y0 = 800
    gap = 18
    stream_cmds = [f"BT /F1 12 Tf 50 {y0} Td ({lines[0]}) Tj"]
    for ln in lines[1:]:
        safe = ln.replace('(', '[').replace(')', ']')
        stream_cmds.append(f"0 -{gap} Td ({safe}) Tj")
    stream_cmds.append("ET")
    stream_text = "\n".join(stream_cmds) + "\n"
    data = stream_text.encode('utf-8')
    length = len(data)
    objs = []
    xrefs = []
    out = []
    def add(s: str):
        pos = sum(len(p) for p in out)
        out.append(s)
        xrefs.append(pos)
    out.append("%PDF-1.4\n%\xFF\xFF\xFF\xFF\n")
    add("1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n")
    add("2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n")
    add("3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n")
    add(f"4 0 obj << /Length {length} >> stream\n{stream_text}endstream\nendobj\n")
    add("5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n")
    xref_start = sum(len(p) for p in out)
    xref = ["xref\n0 6\n0000000000 65535 f \n"]
    for pos in xrefs:
        xref.append(f"{pos:010d} 00000 n \n")
    out.append("".join(xref))
    out.append(f"trailer << /Size 6 /Root 1 0 R >>\nstartxref\n{xref_start}\n%%EOF\n")
    os.makedirs(os.path.dirname(pdf_path), exist_ok=True)
    with open(pdf_path, 'w', encoding='utf-8') as f:
        f.write("".join(out))

def open_manual():
    pdf_path = os.path.join(app_dir(), 'Instrukcja_Obslugi.pdf')
    if not os.path.exists(pdf_path):
        try:
            _generate_manual_pdf(pdf_path)
        except Exception as e:
            err("Błąd", f"Nie udało się wygenerować instrukcji: {e}")
            return
    try:
        if sys.platform.startswith('win'):
            os.startfile(pdf_path)  # type: ignore
        elif sys.platform == 'darwin':
            subprocess.Popen(['open', pdf_path])
        else:
            subprocess.Popen(['xdg-open', pdf_path])
    except Exception as e:
        err("Błąd", f"Nie udało się otworzyć PDF: {e}")

def main():
    load_settings()
    root = tk.Tk()
    root.title("Zbieranie Odczytów Galwanometru")
    # Zwiększona wysokość aby sekcje instrukcji + przyciski mieściły się bez przewijania
    root.geometry("700x640")
    try:
        root.minsize(700, 640)
    except Exception:
        pass

    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure("TButton", font=("Arial", 12), padding=6)
    style.configure("TLabel", font=("Arial", 12), padding=6)

    root.grid_rowconfigure(0, weight=1)
    root.grid_columnconfigure(0, weight=1)

    main_frame = ttk.Frame(root)
    main_frame.grid(row=0, column=0, sticky="nsew")
    main_frame.grid_rowconfigure(0, weight=1)
    main_frame.grid_columnconfigure(0, weight=1)

    menubar = tk.Menu(root)
    filemenu = tk.Menu(menubar, tearoff=0)
    filemenu.add_command(label="Nowa analiza", command=select_video)
    filemenu.add_command(label="Opcje", command=open_options_window)
    filemenu.add_command(label="Powrót do głównego menu", command=lambda: (root.deiconify(), root.lift()))
    filemenu.add_separator()
    filemenu.add_command(label="Wyjście", command=root.quit)
    menubar.add_cascade(label="Plik", menu=filemenu)
    menubar.add_command(label="Wyniki", command=show_results_table)
    helpmenu = tk.Menu(menubar, tearoff=0)
    helpmenu.add_command(label="Pomoc (kroki)", command=open_help_window)
    helpmenu.add_command(label="O programie", command=show_about)
    menubar.add_cascade(label="Pomoc", menu=helpmenu)
    root.config(menu=menubar)

    # Panel instrukcji w układzie 2x2 (1&2 obok siebie, poniżej 3&4) – bez dużego nagłówka
    instr_frame = ttk.Frame(main_frame)
    instr_frame.grid(row=0, column=0, sticky="ew", pady=(8, 12))
    for c in range(2):
        instr_frame.grid_columnconfigure(c, weight=1)

    sections = [
        ("1. Kalibracja skali", [
            "Wejdź w menu 'Opcje' → 'Wyznacz punkty z wideo'.",
            "Wybierz plik wideo do kalibracji.",
            "Kliknij kolejno punkty: 7, 0, -7 na wyświetlonej klatce.",
            "Zapisz zmiany przyciskiem 'Zapisz' lub zamknij okno kalibracji."
        ]),
        ("2. Rozpoczęcie analizy", [
            "Kliknij 'Wybierz plik MP4' i wskaż plik do analizy.",
            "Ustaw parametry (FPS / zakres czasu) jeśli potrzebujesz.",
            "Kliknij 'Rozpocznij analizę'.",
            "Poczekaj na komunikat i potwierdź 'OK'."
        ]),
        ("3. Zapis wyników", [
            "Wpisz nazwę zapisu oraz (opcjonalnie) napięcie i rezystancję.",
            "Kliknij 'Zapisz wynik'.",
            "Potwierdź komunikaty CSV i wideo (OK).",
            "Zamknij okno zapisu (i parametry jeśli otwarte)."
        ]),
        ("4. Przegląd wyników", [
            "Kliknij 'Wczytaj wyniki' lub użyj menu 'Wyniki'.",
            "Znajdź zapis w tabeli.",
            "'Wykres' – podgląd przebiegu (2 kliknięcia: Δt).",
            "'Nagranie' – wideo z detekcjami.",
            "'Usuń' – kasuje wybrany wynik."
        ])
    ]

    def build_section(parent, title, lines):
        box = ttk.Frame(parent, padding=(4, 2, 4, 2))
        ttk.Label(box, text=title, font=("Arial", 12, "bold"), anchor="w").pack(anchor="w")
        for ln in lines:
            ttk.Label(box, text=f"• {ln}", font=("Arial", 10), wraplength=320, justify="left").pack(anchor="w", padx=(10,0))
        return box

    for idx, (title, lines) in enumerate(sections):
        r = idx // 2
        c = idx % 2
        sec = build_section(instr_frame, title, lines)
        sec.grid(row=r, column=c, sticky="nsew", padx=4, pady=4)

    btn_row_start = 2

    ttk.Button(main_frame, text="Wybierz plik MP4", command=select_video).grid(row=btn_row_start, column=0, pady=5, sticky="ew")
    ttk.Button(main_frame, text="Opcje", command=open_options_window).grid(row=btn_row_start+1, column=0, pady=5, sticky="ew")
    ttk.Button(main_frame, text="Wczytaj wyniki", command=show_results_table).grid(row=btn_row_start+2, column=0, pady=5, sticky="ew")

    root.mainloop()

if __name__ == "__main__":
    main()
