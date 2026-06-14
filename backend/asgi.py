import os
from django.core.asgi import get_asgi_application
from channels.routing import ProtocolTypeRouter, URLRouter
from channels.auth import AuthMiddlewareStack
import vision.routing
from vision.mqtt import start_mqtt_relay

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'backend.settings')

# Start the background MQTT relay
start_mqtt_relay()

application = ProtocolTypeRouter({
    "http": get_asgi_application(),
    "websocket": AuthMiddlewareStack(
        URLRouter(
            vision.routing.websocket_urlpatterns
        )
    ),
})
