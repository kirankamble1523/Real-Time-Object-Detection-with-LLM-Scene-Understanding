# Real-Time Object Detection with LLM Scene Understanding

A multimodal AI system that combines YOLOv8 real-time object detection with GPT-4o language understanding — detected objects are passed as structured prompts to generate human-readable scene descriptions, with semantic search over stored scene history via ChromaDB.

---

## Overview

Most object detection systems just draw bounding boxes. This project goes further — it **understands** what's happening in a scene by pairing YOLOv8's vision with GPT-4o's language reasoning. The result is a system that can describe scenes in plain English and answer natural language queries like *"find all scenes with people near vehicles"* across processed image history.

---

## Features

- **Real-time object detection** — YOLOv8 detects and localizes objects in live or uploaded media
- **LLM scene understanding** — detected objects are structured into prompts and sent to GPT-4o for natural language scene descriptions
- **Semantic scene search** — ChromaDB stores scene embeddings; query across history in plain English
- **Modular vision-language pipeline** — clean separation between detection, prompt construction, and LLM inference
- **Streamlit interface** — interactive UI supporting both live webcam and uploaded video/image input
- **Frame preprocessing** — OpenCV handles resizing, normalization, and bounding box extraction

---

## Tech Stack

| Layer | Tools |
|---|---|
| Language | Python |
| Object Detection | YOLOv8 (Ultralytics) |
| Frame Processing | OpenCV |
| LLM Orchestration | LangChain |
| Language Model | OpenAI GPT-4o |
| Vector Database | ChromaDB |
| Frontend | Streamlit |

---

## Pipeline Architecture

```
Input (Webcam / Image / Video)
          │
          ▼
OpenCV Frame Preprocessing
(resize, normalize, extract frames)
          │
          ▼
YOLOv8 Object Detection
(bounding boxes + class labels + confidence)
          │
          ▼
Dynamic Prompt Construction
(structured scene context → LangChain)
          │
          ▼
GPT-4o Scene Understanding
(human-readable description)
          │
     ┌────┴────┐
     ▼         ▼
ChromaDB     Streamlit UI
(store        (display scene
embeddings)    + description)
     │
     ▼
Semantic Search
("find scenes with people near vehicles")
```

---

## Getting Started

### Prerequisites

- Python 3.9+
- OpenAI API key
- Webcam (optional, for live mode)

### Installation

```bash
git clone https://github.com/kirankamble1523/Brain-Tumor-Detection-Using-Deep-Learning-MRI-Images-Detection-Using-Computer-Vision
cd Brain-Tumor-Detection-Using-Deep-Learning-MRI-Images-Detection-Using-Computer-Vision
pip install -r requirements.txt
```

### Set up environment variables

```bash
cp .env.example .env
# Add your OpenAI API key
OPENAI_API_KEY=your_key_here
```

### Run the app

```bash
streamlit run app.py
```

---

## Example Output

**Input frame:** Street scene with pedestrians and cars

**YOLOv8 detections:**
```
person (0.94), car (0.91), traffic_light (0.87), bicycle (0.76)
```

**GPT-4o scene description:**
```
A busy urban intersection with multiple pedestrians crossing the street. 
Two cars are stopped at a red traffic light on the right. A cyclist is 
visible near the sidewalk, suggesting moderate daytime traffic.
```

---

## Semantic Search

All scene descriptions are embedded and stored in ChromaDB. Query across your processed history:

```python
results = scene_db.query("find all scenes with people near vehicles")
```

Returns ranked scene matches with timestamps and frame references.

---

## Project Structure

```
├── app.py                      # Streamlit entry point
├── detection/
│   └── yolo_detector.py        # YOLOv8 detection wrapper
├── vision/
│   └── frame_processor.py      # OpenCV preprocessing
├── llm/
│   ├── prompt_builder.py       # Dynamic prompt construction
│   └── scene_understander.py   # GPT-4o integration via LangChain
├── search/
│   └── scene_store.py          # ChromaDB embedding + retrieval
├── requirements.txt
└── .env.example
```

---

## Skills Demonstrated

- Multimodal AI pipeline design (vision + language)
- Real-time object detection with YOLOv8
- LLM prompt engineering and structured context passing
- Vector database integration (ChromaDB) for semantic search
- OpenCV frame preprocessing and bounding box extraction
- Modular, extensible Python architecture

---

## Author

**Kiran Kamble**  
AI & ML Engineering Graduate — Savitribai Phule Pune University  
[LinkedIn](https://linkedin.com) · [Portfolio](https://kirankamble.co.in03@gmail.com) · [GitHub](https://github.com/kirankamble1523)
