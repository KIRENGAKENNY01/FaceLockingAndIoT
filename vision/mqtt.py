import json
import threading
import paho.mqtt.client as mqtt
from asgiref.sync import async_to_sync
from channels.layers import get_channel_layer

def start_mqtt_relay():
    broker = '157.173.101.159'
    team_id = 'third_team'
    topic = f"vision/{team_id}/movement"
    
    channel_layer = get_channel_layer()

    def on_connect(client, userdata, flags, rc, properties=None):
        print(f"MQTT Relay Thread: Connected with code {rc}")
        client.subscribe(topic)

    def on_message(client, userdata, msg):
        try:
            payload = json.loads(msg.payload.decode())
            print(f"MQTT Relay Thread: Received message on {msg.topic}: {payload}")
            # Broadcast to Channel Group
            async_to_sync(channel_layer.group_send)(
                "vision_updates",
                {
                    "type": "vision.message",
                    "message": {
                        "topic": msg.topic,
                        "data": payload
                    }
                }
            )
            print(f"MQTT Relay Thread: Broadcasted to WebSocket group")
        except Exception as e:
            print(f"MQTT Relay Thread: Error processing message: {e}")
            pass

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.on_connect = on_connect
    client.on_message = on_message

    def run():
        client.connect(broker, 1883, 60)
        client.loop_forever()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    print("MQTT Relay Thread started background task.")
