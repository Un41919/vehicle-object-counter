# Vehicle Object Counter using OpenCV

A simple vehicle object counting project developed using Python and OpenCV. The project demonstrates several computer vision techniques including RGB channel separation, contour detection, vehicle tracking, and vehicle counting using Background Subtraction (MOG2).

## Project Structure

```
week13-ObjectCounter/
│── Cars.py
│── cobafps.py
│── itungmobil.py
│── kedua.py
│── matriks.py
│── mobilkontur.py
│── mobilkotak.py
│── mobiltrack.py
│── morfomobil.py
│── pertama.py
│── splitRGB.py
│── README.md
│── requirements.txt
│── .gitignore
│
├── Frame/
├── Screenshots_Output/
```

---

## Features

- RGB Channel Splitting
- Morphological Image Processing
- Contour Detection
- Vehicle Tracking
- Vehicle Counting
- Frame Extraction from Video

---

## Requirements

- Python 3.x
- OpenCV
- NumPy

Install dependencies using:

```bash
pip install -r requirements.txt
```

---

## Run

Run any of the following scripts depending on the demonstration:

```bash
python pertama.py
```

```bash
python splitRGB.py
```

```bash
python mobilkontur.py
```

```bash
python mobiltrack.py
```

```bash
python itungmobil.py
```

---

## Output Examples

### Vehicle Tracking

![Vehicle Tracking](Screenshots_Output/mobiltrack.png)

### Vehicle Counting

![Vehicle Counting](Screenshots_Output/itungmobil.png)

### RGB Channel Split

![RGB Split](Screenshots_Output/splitRGB.png)

---

## Dataset

The video file `highway.mp4` is **not included** in this repository because its size exceeds GitHub's 100 MB file limit.

To run this project, place your own highway traffic video in the project root directory and name it:

```
highway.mp4
```

---

## Technologies

- Python
- OpenCV
- NumPy

---

## Author

Created as a Computer Vision / Object Detection practice project.
