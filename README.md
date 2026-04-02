# ParkHawk

ParkHawk is a desktop app for marking parking bays manually and running occupancy detection on parking-lot videos.

## Requirements

- Python 3.11 or newer
- `pip`

## Setup

```bash
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Run

```bash
python MyApp.py
```

## Workflow

1. Select a parking video.
2. Open Region Studio.
3. Mark four corners for each bay.
4. Use the keyboard shortcuts shown in Region Studio.
5. Run detection.
