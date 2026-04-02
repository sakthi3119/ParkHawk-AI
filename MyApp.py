import os
from pathlib import Path
import tkinter as tk
from tkinter import filedialog
import traceback

PROJECT_DIR = Path(__file__).resolve().parent
os.environ.setdefault("KIVY_HOME", str(PROJECT_DIR / ".kivy"))

import cv2
from kivy.app import App
from kivy.core.window import Window
from kivy.properties import BooleanProperty, StringProperty
from kivy.uix.floatlayout import FloatLayout

from final import regionconversion, run
from set_regions import SmartCarParking


def pick_font(*filenames):
    fonts_dir = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for filename in filenames:
        font_path = fonts_dir / filename
        if font_path.exists():
            return str(font_path)
    return ""


TITLE_FONT = pick_font("bahnschrift.ttf", "segoeuib.ttf", "calibrib.ttf", "verdana.ttf")
BODY_FONT = pick_font("segoeui.ttf", "calibri.ttf", "verdana.ttf")
BODY_BOLD_FONT = pick_font("segoeuib.ttf", "calibrib.ttf", "verdanab.ttf", "bahnschrift.ttf")
DEFAULT_PREVIEW = str(PROJECT_DIR / "background.png")

Window.minimum_size = (1100, 760)
if Window.width < 1100 or Window.height < 760:
    Window.size = (1280, 820)
Window.clearcolor = (0.04, 0.06, 0.10, 1)


def select_video_file():
    root = tk.Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(filetypes=[("Video files", "*.mp4 *.avi *.mkv")])
    root.destroy()
    return file_path


class MyWidget(FloatLayout):
    has_video = BooleanProperty(False)
    has_region_file = BooleanProperty(False)
    video_path = StringProperty("")
    region_file_path = StringProperty("")
    status_text = StringProperty("Select a parking video to begin with ParkHawk.")
    video_name = StringProperty("No video selected")
    region_name = StringProperty("No region layout saved yet")
    output_name = StringProperty("Output will appear here after detection")
    preview_image_source = StringProperty(DEFAULT_PREVIEW)

    def set_status(self, message):
        self.status_text = message

    def create_preview_image(self, video_path):
        preview_dir = PROJECT_DIR / ".kivy" / "previews"
        preview_dir.mkdir(parents=True, exist_ok=True)
        preview_path = preview_dir / f"{Path(video_path).stem}_preview.png"

        if preview_path.exists():
            return str(preview_path)

        video_capture = cv2.VideoCapture(video_path)
        success, frame = video_capture.read()
        video_capture.release()

        if success:
            cv2.imwrite(str(preview_path), frame)
            return str(preview_path)
        return DEFAULT_PREVIEW

    def select_video(self):
        file_path = select_video_file()
        if not file_path:
            self.set_status("Video selection cancelled.")
            return

        self.video_path = file_path
        self.region_file_path = str(Path(file_path).with_suffix(".p"))
        self.video_name = Path(file_path).name
        self.preview_image_source = self.create_preview_image(file_path)
        self.has_video = True

        region_file = Path(self.region_file_path)
        if region_file.exists():
            self.has_region_file = True
            self.region_name = region_file.name
            self.set_status(f"{self.video_name} is ready. Existing regions found in {region_file.name}.")
        else:
            self.has_region_file = False
            self.region_name = "No region layout saved yet"
            self.set_status(f"{self.video_name} is loaded. Open Region Studio to mark parking bays.")

        self.output_name = "Output will appear here after detection"

    def set_region(self):
        if not self.video_path:
            self.set_status("Select a video before opening Region Studio.")
            return

        try:
            self.set_status("Region Studio opened. Save regions there and return when the layout is ready.")
            SmartCarParking(self.video_path, self.region_file_path).run1()
            if Path(self.region_file_path).exists():
                self.has_region_file = True
                self.region_name = Path(self.region_file_path).name
                self.set_status(f"Region layout saved to {self.region_name}. You can run detection now.")
            else:
                self.set_status("Region Studio closed without saving a region file.")
        except Exception as exc:
            self.set_status(f"Region selection failed: {exc}")
            traceback.print_exc()

    def detect(self):
        if not self.video_path:
            self.set_status("Select a video before starting detection.")
            return

        region_path = Path(self.region_file_path)
        if not region_path.exists():
            self.set_status(f"Region file not found: {region_path.name}. Open Region Studio first.")
            return

        try:
            self.set_status("Detection is running. This may take a little while on CPU.")
            regions = regionconversion(str(region_path))
            if not regions:
                self.set_status("No parking regions were found in the region file.")
                return

            output_path = run(self.video_path, regions, overallcount=0, total=len(regions))
            self.output_name = Path(output_path).name
            self.set_status(f"Detection finished. Output saved to {self.output_name}.")
        except Exception as exc:
            self.set_status(f"Detection failed: {exc}")
            traceback.print_exc()

    def reset_process(self):
        self.video_path = ""
        self.region_file_path = ""
        self.has_video = False
        self.has_region_file = False
        self.video_name = "No video selected"
        self.region_name = "No region layout saved yet"
        self.output_name = "Output will appear here after detection"
        self.preview_image_source = DEFAULT_PREVIEW
        self.set_status("Select a parking video to begin with ParkHawk.")


class MyApp(App):
    kv_file = str(PROJECT_DIR / "parkhawk.kv")
    title_font = StringProperty(TITLE_FONT)
    body_font = StringProperty(BODY_FONT)
    body_font_bold = StringProperty(BODY_BOLD_FONT)

    def build(self):
        self.title = "ParkHawk"
        return MyWidget()


if __name__ == "__main__":
    MyApp().run()
