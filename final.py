import argparse
from pathlib import Path

import cv2
import numpy as np
import pickle
import torch
from shapely.geometry import Polygon
from shapely.geometry.point import Point
from ultralytics import YOLO
from ultralytics.utils.files import increment_path
from ultralytics.utils.plotting import Annotator, colors


def regionconversion(region_path):
    region_path = Path(region_path)
    if not region_path.exists():
        raise FileNotFoundError(f"Region file '{region_path}' does not exist.")

    with region_path.open("rb") as region_file:
        parked_car_boxes = pickle.load(region_file)

    counting_regions = []
    for index, parked_car_box in enumerate(parked_car_boxes, start=1):
        polygon_points = [(int(point[0]), int(point[1])) for point in parked_car_box]
        if len(polygon_points) < 3:
            continue

        counting_regions.append(
            {
                "name": f"Region {index}",
                "polygon": Polygon(polygon_points),
                "region_color": (0, 200, 0),
                "text_color": (255, 255, 255),
            }
        )

    return counting_regions


def run(source, region, overallcount=0, total=None, weights="yolov8n.pt", show_window=True):
    del overallcount

    source_path = Path(source)
    if not source_path.exists():
        raise FileNotFoundError(f"Source path '{source_path}' does not exist.")

    weights_path = Path(weights)
    if not weights_path.exists():
        raise FileNotFoundError(f"Model weights '{weights_path}' do not exist.")

    counting_regions = list(region)
    if not counting_regions:
        raise ValueError("At least one parking region is required for detection.")

    total = total or len(counting_regions)

    model = YOLO(str(weights_path))
    if torch.cuda.is_available():
        model.to("cuda")

    names = model.model.names

    videocapture = cv2.VideoCapture(str(source_path))
    if not videocapture.isOpened():
        raise RuntimeError(f"Unable to open video source '{source_path}'.")

    frame_width = int(videocapture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(videocapture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = videocapture.get(cv2.CAP_PROP_FPS) or 30.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    save_dir = increment_path(Path("ultralytics_rc_output") / "exp", exist_ok=False)
    save_dir.mkdir(parents=True, exist_ok=True)
    output_path = save_dir / f"{source_path.stem}.mp4"
    video_writer = cv2.VideoWriter(str(output_path), fourcc, fps, (frame_width, frame_height))

    try:
        while videocapture.isOpened():
            success, frame = videocapture.read()
            if not success:
                break

            results = model(frame, verbose=False)
            annotator = Annotator(frame, line_width=2, example=str(names))
            occupied_region_ids = set()

            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu()
                classes = boxes.cls.int().cpu().tolist()

                for box, cls in zip(xyxy, classes):
                    annotator.box_label(box, str(names[cls]), color=colors(cls, True))
                    bbox_center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)

                    for region_index, region_data in enumerate(counting_regions):
                        if region_data["polygon"].contains(Point((bbox_center[0], bbox_center[1]))):
                            occupied_region_ids.add(region_index)

            occupied_count = len(occupied_region_ids)
            summary = f"{occupied_count}/{total} occupied"
            cv2.putText(frame, summary, (15, 45), cv2.FONT_HERSHEY_COMPLEX, 1.0, (255, 0, 0), 2)

            for region_index, region_data in enumerate(counting_regions):
                occupied = region_index in occupied_region_ids
                region_color = (0, 0, 255) if occupied else (0, 200, 0)
                polygon_coords = np.array(region_data["polygon"].exterior.coords, dtype=np.int32)
                centroid_x = int(region_data["polygon"].centroid.x)
                centroid_y = int(region_data["polygon"].centroid.y)
                label = f"{region_data['name']} - {'Occupied' if occupied else 'Free'}"

                text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                text_x = centroid_x - text_size[0] // 2
                text_y = centroid_y + text_size[1] // 2

                cv2.rectangle(
                    frame,
                    (text_x - 6, text_y - text_size[1] - 6),
                    (text_x + text_size[0] + 6, text_y + 6),
                    region_color,
                    -1,
                )
                cv2.putText(frame, label, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                cv2.polylines(frame, [polygon_coords], isClosed=True, color=region_color, thickness=2)

            video_writer.write(frame)

            if show_window:
                cv2.imshow("ParkHawk", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        video_writer.release()
        videocapture.release()
        cv2.destroyAllWindows()

    return str(output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("region", type=str, help="Region file path")
    parser.add_argument("--source", type=str, required=True, help="Video file path")
    parser.add_argument("--weights", type=str, default="yolov8n.pt", help="YOLO weights file")
    parser.add_argument("--no-view", action="store_true", help="Disable the OpenCV preview window")
    args = parser.parse_args()

    region_source = regionconversion(args.region)
    output = run(args.source, region_source, total=len(region_source), weights=args.weights, show_window=not args.no_view)
    print(f"Output saved to {output}")
