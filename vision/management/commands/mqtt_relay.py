import json
import time
import paho.mqtt.client as mqtt
from django.core.management.base import BaseCommand
from asgiref.sync import async_to_sync
from channels.layers import get_channel_layer

class Command(BaseCommand):
    help = 'Runs MQTT client to relay messages to WebSockets'

    def handle(self, *args, **options):
        broker = '157.173.101.159'
        team_id = 'third_team'
        topic = f"vision/{team_id}/#"
        
        channel_layer = get_channel_layer()

        def on_connect(client, userdata, flags, rc, properties=None):
            print(f"Connected to MQTT broker with code {rc}")
            client.subscribe(topic)

        def on_message(client, userdata, msg):
            try:
                payload = json.loads(msg.payload.decode())
                print(f"Received MQTT: {msg.topic} -> {payload}")
                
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
            except Exception as e:
                print(f"Error processing MQTT message: {e}")

        # Paho MQTT Client v2 (which is what we installed) handles callbacks slightly differently if using latest
        # But standard v1 syntax often still works or is shimmed.
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        client.on_connect = on_connect
        client.on_message = on_message

        self.stdout.write(self.style.SUCCESS(f"Starting MQTT Relay on {broker}..."))
        client.connect(broker, 1883, 60)
        client.loop_forever()
