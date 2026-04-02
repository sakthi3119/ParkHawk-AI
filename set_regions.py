import argparse
import os
from pathlib import Path
import pickle

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon
from matplotlib.widgets import PolygonSelector


plt.rcParams.update(
    {
        "font.family": "Segoe UI",
        "figure.facecolor": "#EEF4FF",
        "axes.facecolor": "#F7FAFF",
        "savefig.facecolor": "#EEF4FF",
        "toolbar": "None",
    }
)

PRIMARY = "#2F6BFF"
PRIMARY_DARK = "#0E1A33"
SECONDARY_TEXT = "#52607A"
PANEL = "#F9FBFF"
PANEL_BORDER = "#D7E1F3"
REGION_FILL = (0.19, 0.47, 0.96, 0.20)
REGION_EDGE = (0.19, 0.47, 0.96, 0.98)


class SmartCarParking:
    def __init__(self, video_path, save_path):
        self.video_path = video_path
        self.save_path = save_path if save_path.endswith(".p") else save_path + ".p"
        self.points = []
        self.prev_points = []
        self.total_points = []
        self.breaker = False
        self.rgb_image = None
        self.globSelect = None
        self.request_new_figure = False
        self.figure = None
        self.ax = None
        self.header_ax = None
        self.sidebar_ax = None
        self.status_artist = None
        self.saved_region_artists = []
        self.status_message = "Draw four corners, then press N to save."
        self.load_existing_data()

    def load_existing_data(self):
        if os.path.exists(self.save_path):
            try:
                with open(self.save_path, "rb") as saved_file:
                    loaded_points = pickle.load(saved_file)
                self.total_points = [np.array(points, dtype=np.int32) for points in loaded_points]
            except (EOFError, pickle.UnpicklingError):
                print("Error loading data from", self.save_path, ". Starting fresh.")
                self.total_points = []

    def save_data(self):
        Path(self.save_path).parent.mkdir(parents=True, exist_ok=True)
        with open(self.save_path, "wb") as saved_file:
            pickle.dump(self.total_points, saved_file, protocol=pickle.HIGHEST_PROTOCOL)
        print("Data saved in", self.save_path, "file")

    def set_status(self, message):
        self.status_message = message
        if self.status_artist is not None:
            self.status_artist.set_text(message)
        if self.figure is not None:
            self.figure.canvas.draw_idle()

    def draw_saved_regions(self):
        if self.ax is None:
            return

        for artist in self.saved_region_artists:
            artist.remove()
        self.saved_region_artists.clear()

        for index, points in enumerate(self.total_points, start=1):
            polygon = Polygon(
                points,
                closed=True,
                facecolor=REGION_FILL,
                edgecolor=REGION_EDGE,
                linewidth=2.3,
                joinstyle="round",
            )
            self.ax.add_patch(polygon)
            self.saved_region_artists.append(polygon)

            center_x, center_y = np.mean(points[:, 0]), np.mean(points[:, 1])
            index_label = self.ax.text(
                center_x,
                center_y,
                str(index),
                color="white",
                fontsize=12,
                fontweight="bold",
                ha="center",
                va="center",
                bbox={"boxstyle": "round,pad=0.3", "facecolor": PRIMARY, "edgecolor": "none"},
            )
            self.saved_region_artists.append(index_label)

        if self.figure is not None:
            self.figure.canvas.draw_idle()

    def save_current_region(self, _event=None):
        pts = np.array(self.points, dtype=np.int32)
        unique_points = {tuple(int(value) for value in point) for point in pts.tolist()} if len(pts) else set()

        if len(unique_points) != 4:
            self.set_status("Select exactly four distinct corners before saving.")
            return

        if len(self.prev_points) and np.array_equal(pts, np.array(self.prev_points, dtype=np.int32)):
            self.set_status("That region is already saved. Press Q for a new one.")
            return

        self.total_points.append(pts)
        self.prev_points = pts.tolist()
        self.save_data()
        self.draw_saved_regions()
        self.set_status(f"Region {len(self.total_points)} saved. Press Q for a new region or B to finish.")

    def clear_last_region(self, _event=None):
        if not self.total_points:
            self.set_status("There is no saved region to clear.")
            return

        self.total_points.pop()
        self.save_data()
        self.draw_saved_regions()
        self.set_status("Last saved region removed.")

    def start_new_region(self, _event=None):
        self.set_status("Starting a new region. Draw four corners, then press N.")
        self.request_new_figure = True
        plt.close(self.figure)

    def finish_session(self, _event=None):
        self.request_new_figure = False
        self.breaker = True
        if self.globSelect is not None:
            self.globSelect.disconnect()
        self.save_data()
        plt.close(self.figure)

    def handle_close(self, _event):
        if self.request_new_figure:
            return
        if not self.breaker and self.total_points:
            self.save_data()
        self.breaker = True

    def onkeypress(self, event):
        if event.key == "n":
            self.save_current_region()
        elif event.key == "q":
            self.start_new_region()
        elif event.key == "b":
            self.finish_session()
        elif event.key in {"backspace", "delete"}:
            self.clear_last_region()

    def initialize_video_capture(self):
        video_capture = cv2.VideoCapture(self.video_path)
        success, frame = video_capture.read()
        video_capture.release()
        if not success:
            raise RuntimeError(f"Unable to load the first frame from '{self.video_path}'.")
        self.rgb_image = frame[:, :, ::-1]

    def create_interface(self):
        self.figure = plt.figure(figsize=(15.5, 9), facecolor="#EEF4FF")
        try:
            self.figure.canvas.manager.set_window_title("ParkHawk - Region Studio")
        except Exception:
            pass

        grid = self.figure.add_gridspec(
            12,
            24,
            left=0.035,
            right=0.975,
            top=0.94,
            bottom=0.055,
            wspace=0.42,
            hspace=0.30,
        )

        self.header_ax = self.figure.add_subplot(grid[0:2, 0:17])
        self.ax = self.figure.add_subplot(grid[2:12, 0:17])
        self.sidebar_ax = self.figure.add_subplot(grid[0:12, 18:23])

        self.header_ax.set_xticks([])
        self.header_ax.set_yticks([])
        self.header_ax.set_facecolor("#EEF4FF")
        for spine in self.header_ax.spines.values():
            spine.set_visible(False)

        self.header_ax.text(0.0, 0.70, "Region Studio", fontsize=26, fontweight="bold", color=PRIMARY_DARK)
        self.header_ax.text(
            0.0,
            0.25,
            "Draw the parking polygon on the image and use the keyboard to save, clear, or finish.",
            fontsize=12.5,
            color=SECONDARY_TEXT,
            va="bottom",
        )

        self.ax.set_facecolor("#0F172A")
        self.ax.imshow(self.rgb_image)
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        for spine in self.ax.spines.values():
            spine.set_visible(False)

        self.sidebar_ax.set_facecolor(PANEL)
        self.sidebar_ax.set_xticks([])
        self.sidebar_ax.set_yticks([])
        for spine in self.sidebar_ax.spines.values():
            spine.set_edgecolor(PANEL_BORDER)
            spine.set_linewidth(1.2)

        self.sidebar_ax.text(0.10, 0.94, "Keyboard shortcuts", fontsize=16, fontweight="bold", color=PRIMARY_DARK)
        self.sidebar_ax.text(
            0.10,
            0.84,
            "Use the mouse on the image to place four corners. Then use only these keys:",
            fontsize=11.3,
            color=SECONDARY_TEXT,
            wrap=True,
            va="top",
        )
        self.sidebar_ax.text(
            0.10,
            0.66,
            "N\nQ\nBackspace\nB",
            fontsize=17,
            fontweight="bold",
            color=PRIMARY_DARK,
            va="top",
            linespacing=1.95,
        )
        self.sidebar_ax.text(
            0.32,
            0.66,
            "Save region\nStart new region\nClear last saved region\nFinish and close",
            fontsize=12.5,
            color=SECONDARY_TEXT,
            va="top",
            linespacing=1.95,
        )

        self.status_artist = self.sidebar_ax.text(
            0.10,
            0.10,
            self.status_message,
            fontsize=11,
            color=PRIMARY_DARK,
            va="bottom",
            wrap=True,
            bbox={"boxstyle": "round,pad=0.55", "facecolor": "#F0F5FF", "edgecolor": PANEL_BORDER},
        )

        self.draw_saved_regions()
        self.globSelect = SelectFromCollection(self.ax, self)
        self.figure.canvas.mpl_connect("key_press_event", self.onkeypress)
        self.figure.canvas.mpl_connect("close_event", self.handle_close)

    def run1(self):
        self.initialize_video_capture()
        while True:
            self.request_new_figure = False
            self.create_interface()
            plt.show()

            if self.globSelect is not None:
                self.globSelect.disconnect()

            if self.breaker or not self.request_new_figure:
                break


class SelectFromCollection:
    def __init__(self, ax, parent):
        self.canvas = ax.figure.canvas
        self.parent = parent
        self.poly = PolygonSelector(
            ax,
            self.onselect,
            useblit=True,
            props={"color": "#6FA8FF", "linewidth": 2.4, "alpha": 0.98},
            handle_props={"markerfacecolor": "white", "markeredgecolor": PRIMARY, "markersize": 7, "alpha": 1},
            grab_range=12,
        )

    def onselect(self, verts):
        self.parent.points = verts
        self.parent.set_status("Polygon ready. Press N to save or Q to start a new region.")
        self.canvas.draw_idle()

    def disconnect(self):
        self.poly.disconnect_events()
        self.canvas.draw_idle()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('video_path', help="Path of video file")
    parser.add_argument('--out_file', help="Name of the output file")
    args = parser.parse_args()

    app = SmartCarParking(args.video_path, args.out_file)
    app.run1()
