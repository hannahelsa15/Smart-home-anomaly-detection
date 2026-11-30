
#include <WiFi.h>
#include <PubSubClient.h>
#include <DHT.h>

// ---------- SENSOR CONFIGURATION ----------
#define DHT_PIN 21
#define DHT_TYPE DHT11
#define LED_PIN 5

DHT dht(DHT_PIN, DHT_TYPE);

// ---------- WIFI CONFIGURATION ----------
// Enter your actual Wi-Fi credentials locally.
const char* WIFI_SSID = "YOUR_WIFI_SSID";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";

// ---------- MQTT CONFIGURATION ----------
const char* MQTT_SERVER = "YOUR_MQTT_BROKER_IP";
const int MQTT_PORT = 1883;
const char* MQTT_USERNAME = "YOUR_MQTT_USERNAME";
const char* MQTT_PASSWORD = "YOUR_MQTT_PASSWORD";

const char* MQTT_TOPIC = "smarthome/sensors/esp32_01";
const char* MQTT_CLIENT_ID = "esp32_01";

WiFiClient espClient;
PubSubClient mqttClient(espClient);

// ---------- TIMING ----------
unsigned long previousMillis = 0;
const unsigned long sensorInterval = 2000;

unsigned long sequenceNumber = 0;

// ---------- WIFI CONNECTION ----------
void connectWiFi() {
  Serial.print("[WIFI] Connecting");

  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }

  Serial.println();
  Serial.println("[WIFI] Connected successfully");
  Serial.print("[WIFI] ESP32 IP: ");
  Serial.println(WiFi.localIP());
}

// ---------- MQTT CONNECTION ----------
void reconnectMQTT() {
  while (!mqttClient.connected()) {
    Serial.print("[MQTT] Connecting to broker...");

    if (mqttClient.connect(
          MQTT_CLIENT_ID,
          MQTT_USERNAME,
          MQTT_PASSWORD)) {

      Serial.println("Connected successfully");
    } else {
      Serial.print("Failed, state: ");
      Serial.println(mqttClient.state());
      delay(3000);
    }
  }
}

// ---------- SETUP ----------
void setup() {
  Serial.begin(115200);
  delay(1000);

  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);

  dht.begin();

  Serial.println("\n[SYSTEM] ESP32 Smart Home Starting");
  Serial.println("[SYSTEM] LED OFF");
  Serial.println("[SYSTEM] Relay control disabled");

  connectWiFi();

  mqttClient.setServer(MQTT_SERVER, MQTT_PORT);
  mqttClient.setKeepAlive(30);

  reconnectMQTT();
}

// ---------- MAIN LOOP ----------
void loop() {

  if (WiFi.status() != WL_CONNECTED) {
    connectWiFi();
  }

  if (!mqttClient.connected()) {
    reconnectMQTT();
  }

  mqttClient.loop();

  unsigned long currentMillis = millis();

  if (currentMillis - previousMillis >= sensorInterval) {
    previousMillis = currentMillis;

    float humidity = dht.readHumidity();
    float temperature = dht.readTemperature();

    if (isnan(humidity) || isnan(temperature)) {
      Serial.println("[ERROR] DHT11 reading failed");
      return;
    }

    sequenceNumber++;

    Serial.print("[SENSOR] Temperature: ");
    Serial.print(temperature);
    Serial.println(" C");

    Serial.print("[SENSOR] Humidity: ");
    Serial.print(humidity);
    Serial.println(" %");

    // Create JSON telemetry message
    char payload[200];

    snprintf(
      payload,
      sizeof(payload),
      "{\"schema_version\":1,\"device_id\":\"esp32_01\",\"sequence\":%lu,\"temperature_c\":%.2f,\"humidity_pct\":%.2f}",
      sequenceNumber,
      temperature,
      humidity
    );

    // Publish sensor data to Raspberry Pi
    if (mqttClient.publish(MQTT_TOPIC, payload)) {
      Serial.println("[MQTT] Data published successfully");
      Serial.println(payload);
    } else {
      Serial.println("[MQTT] Publish failed");
    }

    // Keep LED OFF
    digitalWrite(LED_PIN, LOW);
  }
}

