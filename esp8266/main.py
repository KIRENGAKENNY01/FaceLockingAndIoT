import machine
import umqtt.robust as mqtt
import json
import time
import network

# --- Configuration ---
WIFI_SSID = "Your_WiFi_SSID"
WIFI_PASS = "Your_WiFi_Password"
MQTT_BROKER = "157.173.101.159"
TEAM_ID = "third_team"
TOPIC_MOVEMENT = "vision/{}/movement".format(TEAM_ID)

# Servo settings (GPIO 5 / D1 on many ESP8266)
SERVO_PIN = 5
servo = machine.PWM(machine.Pin(SERVO_PIN), freq=50)

# Calibration: duties for 0-180 degrees (approx 40 to 115 for ESP8266)
CENTER_DUTY = 77
LEFT_DUTY = 110
RIGHT_DUTY = 45

# --- Wifi Setup ---
def connect_wifi():
    wlan = network.WLAN(network.STA_IF)
    wlan.active(True)
    if not wlan.isconnected():
        print('Connecting to WiFi...')
        wlan.connect(WIFI_SSID, WIFI_PASS)
        while not wlan.isconnected():
            pass
    print('WiFi connected:', wlan.ifconfig())

# --- MQTT Callback ---
def on_message(topic, msg):
    try:
        data = json.loads(msg)
        status = data.get("status")
        print("Received:", status)
        
        if status == "MOVE_LEFT":
            servo.duty(LEFT_DUTY)
        elif status == "MOVE_RIGHT":
            servo.duty(RIGHT_DUTY)
        elif status == "CENTERED":
            servo.duty(CENTER_DUTY)
        elif status == "NO_FACE":
            # Optional: do nothing or return to center
            pass
    except Exception as e:
        print("Error:", e)

# --- Main Logic ---
def main():
    connect_wifi()
    
    client = mqtt.MQTTClient(TEAM_ID + "_esp", MQTT_BROKER)
    client.set_callback(on_message)
    
    while True:
        try:
            print("Connecting to MQTT...")
            client.connect()
            client.subscribe(TOPIC_MOVEMENT)
            print("Subscribed to", TOPIC_MOVEMENT)
            
            while True:
                client.wait_msg()
                
        except Exception as e:
            print("Connection lost, retrying in 5s...", e)
            time.sleep(5)

if __name__ == "__main__":
    main()
