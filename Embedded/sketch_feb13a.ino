#include <ESP8266WiFi.h>
#include <PubSubClient.h>
#include <Servo.h>

// --- Configuration ---
// WiFi Credentials (from your snippet)
const char* ssid = "EdNet";
const char* password = "Huawei@123";

// MQTT Broker
// For LOCAL TESTING: Use your PC's IP address (e.g., 10.12.73.80) because 'localhost' refers to the ESP itself.
// For VPS DEPLOYMENT: Use "157.173.101.159"
const char* mqtt_server = "157.173.101.159"; 

const int mqtt_port = 1883;
const char* client_id = "third_team";
const char* topic_movement = "vision/third_team/movement";
const char* topic_heartbeat = "vision/third_team/heartbeat";

// Servo Configuration
Servo myServo;
const int servoPin = 14; // GPIO14 corresponds to D5 on NodeMCU
int currentAngle = 90;   // Start at center

// Search Mode Variables
bool isSearching = false;
unsigned long lastSweepTime = 0;
int sweepStep = 2;        // Degrees per sweep step
const int sweepDelay = 30; // Milliseconds between steps

WiFiClient espClient;
PubSubClient client(espClient);

void setup_wifi() {
  delay(10);
  Serial.println();
  Serial.print("Connecting to ");
  Serial.println(ssid);

  WiFi.mode(WIFI_STA);
  WiFi.begin(ssid, password);

  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }

  Serial.println("");
  Serial.println("WiFi connected");
  Serial.print("IP address: ");
  Serial.println(WiFi.localIP());
}

void callback(char* topic, byte* payload, unsigned int length) {
  Serial.print("Message arrived [");
  Serial.print(topic);
  Serial.print("] ");

  // Convert payload to string
  String message = "";
  for (int i = 0; i < length; i++) {
    message += (char)payload[i];
  }
  Serial.println(message);

  // Parse JSON status field (look for "status": "COMMAND")
  int statusStart = message.indexOf("\"status\": \"");
  if (statusStart > 0) {
    statusStart += 11; // Move past "status": "
    int statusEnd = message.indexOf("\"", statusStart);
    if (statusEnd > statusStart) {
      String status = message.substring(statusStart, statusEnd);
      Serial.print("Parsed status: ");
      Serial.println(status);

      if (status == "LEFT") {
        isSearching = false; // Stop searching when tracking
        moveServo(-20); // Move left 5 degrees
      } else if (status == "RIGHT") {
        isSearching = false; // Stop searching when tracking
        moveServo(20); // Move right 5 degrees
      } else if (status == "STOP") {
        isSearching = false; // Stop searching when tracking
        // Hold position - do nothing
        Serial.println("Holding position");
      } else if (status == "SCAN") {
        isSearching = true; // Start 180° search sweep
        Serial.println("No face detected - starting search sweep");
      }
    }
  }
}

void moveServo(int delta) {
  currentAngle += delta;
  if (currentAngle < 0) currentAngle = 0;
  if (currentAngle > 180) currentAngle = 180;
  
  myServo.write(currentAngle);
  Serial.print("Servo Angle: ");
  Serial.println(currentAngle);
}

void reconnect() {
  // Loop until we're reconnected
  while (!client.connected()) {
    Serial.print("Attempting MQTT connection...");
    // Attempt to connect
    if (client.connect(client_id)) {
      Serial.println("connected");
      // Subscribe
      client.subscribe(topic_movement);
    } else {
      Serial.print("failed, rc=");
      Serial.print(client.state());
      Serial.println(" try again in 5 seconds");
      delay(5000);
    }
  }
}

void setup() {
  Serial.begin(115200);
  
  // Setup Servo
  myServo.attach(servoPin);
  myServo.write(currentAngle); // Center

  setup_wifi();
  client.setServer(mqtt_server, mqtt_port);
  client.setCallback(callback);
}

void loop() {
  if (!client.connected()) {
    reconnect();
  }
  client.loop();

  // --- SEARCH SWEEP LOGIC ---
  if (isSearching) {
    unsigned long now = millis();
    if (now - lastSweepTime > sweepDelay) {
      lastSweepTime = now;
      currentAngle += sweepStep;

      // Reverse direction at limits (180° sweep)
      if (currentAngle >= 180) {
        currentAngle = 180;
        sweepStep = -2; // Sweep left
      } else if (currentAngle <= 0) {
        currentAngle = 0;
        sweepStep = 2; // Sweep right
      }

      myServo.write(currentAngle);
      Serial.print("Search sweep - Angle: ");
      Serial.println(currentAngle);
    }
  }

  // Heartbeat every 5 seconds
  static unsigned long lastMsg = 0;
  unsigned long now = millis();
  if (now - lastMsg > 5000) {
    lastMsg = now;
    String heartbeat = "{\"node\": \"esp8266\", \"status\": \"ONLINE\"}";
    client.publish(topic_heartbeat, heartbeat.c_str());
  }
}