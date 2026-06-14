# FaceLock Distributed Vision-Control System

A complete distributed IoT system for real-time face tracking and remote servo control. The system features a PC-based vision node, a Django-based real-time dashboard, and an ESP8266 edge controller.

## 🏗 System Architecture

```mermaid
graph TD
    PC[PC Vision Node] -- "MQTT (json)" --> Broker[MQTT Broker: 157.173.101.159]
    Broker -- "MQTT" --> Django[Django Backend (Relay Thread)]
    Broker -- "MQTT" --> ESP8266[ESP8266 Edge Controller]
    Django -- "WebSockets" --> Web[Real-time Dashboard]
    ESP8266 -- "PWM" --> Servo[Servo Motor]
```

## 🔄 Recognize → Track → Command Pipeline

```mermaid
flowchart TD
    Start[Acquire Camera Frame] --> Det[Face Detection]
    Det --> |Faces found| Emb[Compute Embeddings]
    Det --> |No face found| Scan[Send SCAN command]
    
    Emb --> Match[Compare with stored Template]
    Match --> |Accepted| Target[Identify Target Bounding Box]
    Match --> |Rejected| Scan
    
    Target --> Smooth[Apply EMA Smoothing to Box]
    Smooth --> Centroid[Calculate Face Centroid]
    Centroid --> Err[Compute Horizontal Error x]
    
    Err --> |x < 0.35| Right[Send RIGHT command]
    Err --> |x > 0.65| Left[Send LEFT command]
    Err --> |0.35 <= x <= 0.65| Stop[Send STOP command]
    
    Scan --> MQTT[Publish to MQTT Broker]
    Right --> MQTT
    Left --> MQTT
    Stop --> MQTT
    
    MQTT --> ESP[ESP8266 Subscriber]
    ESP --> ServoAct[Actuate Servo Motor]
```

## 📡 MQTT Topic Specification
**Team Namespace:** `vision/third_team/`

| Topic | Publisher | Description |
|---|---|---|
| `vision/third_team/movement` | PC Node | Movement states: `MOVE_LEFT`, `MOVE_RIGHT`, `CENTERED`, `NO_FACE` |
| `vision/third_team/heartbeat` | PC Node | Node status heartbeat (ONLINE) |

**Payload Format (Movement):**
```json
{
  "status": "MOVE_LEFT",
  "confidence": 0.95,
  "timestamp": 1739433600
}
```

## 🚀 Component Setup

### 1. Django Backend & Dashboard
The backend is built with **Django Channels** and uses **Daphne** as the ASGI server. It includes an integrated MQTT relay thread that broadcasts broker messages to the web dashboard.

**Setup:**
1. Configure your database in `.env` (PostgreSQL).
2. Install dependencies: `pip install django daphne paho-mqtt python-dotenv channels channels-redis psycopg2-binary`
3. Run migrations:
   ```powershell
   python manage.py migrate
   ```
4. Start the server (includes MQTT relay automatically):
   ```powershell
   daphne -b 0.0.0.0 -p 8000 backend.asgi:application
   ```

### 2. PC Vision Node (`src/locking_mqtt.py`)
Tracks a selected face and determines movement commands based on screen position.

**Execution:**
```powershell
python -m src.locking_mqtt
```
*   **Keys:** `n`/`p` to change target, `q` to quit.
*   **Logic:** Normalized X coordinate < 0.4 (Left), > 0.6 (Right), otherwise Centered.

### 3. ESP8266 Edge Controller
The edge controller listens for movement commands and rotates a servo motor to track the face.

**Code:** See `Embedded/sketch_feb13a.ino`.
*   Uses `PubSubClient` for MQTT.
*   Maps states to servo angles (Step size control).

## 🛠 Features
- **Threaded Relay:** MQTT client runs directly inside the Django process for low-latency WebSocket broadcasting.
- **Premium UI:** CSS-heavy dashboard with Orbitron typography, real-time gauges, and live logs.
- **Robust Tracking:** EMA-smoothed bounding boxes and proximity-based reacquisition.

## 📦 Dependencies
- `opencv-python`, `mediapipe`, `onnxruntime` (AI)
- `django`, `daphne`, `channels` (Backend)
- `paho-mqtt` (Communication)
- `postgresql` (Storage)
