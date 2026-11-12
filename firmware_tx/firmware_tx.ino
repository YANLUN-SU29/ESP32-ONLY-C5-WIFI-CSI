#include <WiFi.h>
#include "esp_wifi.h"
#include "esp_now.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

// ===== ESP32-C5 CSI 發射端 (TX) =====
// 取代原本的路由器：以 ESP-NOW 定頻廣播小封包，讓另一片 C5（firmware_rx）量 CSI。
// 需要 arduino-esp32 3.3.0 以上（ESP-IDF 5.5），開發板選「ESP32C5 Dev Module」。
//
// 為什麼不再用路由器：
//   - 取樣率由 TX 的計時器決定，不再受路由器 TCP delayed ACK、省電排程影響
//   - 不必連線、沒有 DHCP/重連空窗，兩片上電就開始收
//   - 封包內帶 TX 序號，RX/PC 端能算出「空中遺失」，這在路由器架構下量不到
#if !CONFIG_IDF_TARGET_ESP32C5
#error "此韌體僅適用 ESP32-C5"
#endif


// ===== 連線參數（必須與 firmware_rx.ino 完全一致）=====
// 0 = 2.4 GHz，1 = 5 GHz
// 5 GHz 波長約 5.7cm（2.4 GHz 為 12.5cm），同樣的胸腔位移造成的相位變化約大一倍，且鄰居較少。
#define WIFI_USE_5G 1

// 通道：選一個附近 AP 少用的通道，並避開自家路由器正在用的通道。
//   5 GHz 只能用非 DFS 通道：36/40/44/48 或 149/153/157/161/165
//   （52~144 是 DFS 通道，需要雷達偵測，ESP32 不能在上面主動發射）
//   2.4 GHz 建議 1、6、11 擇一
#if WIFI_USE_5G
#define CSI_CHANNEL 36
#else
#define CSI_CHANNEL 11
#endif

// 國碼：決定哪些通道可以發射。預設的 "01"（全球安全模式）對 5 GHz 有限制，
// 在台灣使用請設 "TW"。
#define WIFI_COUNTRY "TW"

// TX 自訂 MAC。RX 只收這個來源位址的封包（取代原本的「只收路由器 BSSID」）。
// 第一個 byte 0x1a：bit1=1（本地管理位址，不會撞到出廠 MAC）、bit0=0（單播位址）。
static const uint8_t TX_MAC[6] = {0x1a, 0x00, 0x00, 0x00, 0x00, 0x00};


// ===== 發射頻率 =====
// 每 SEND_INTERVAL_MS 送一個封包 = 每秒 1000/SEND_INTERVAL_MS 筆 CSI。
// 預設 10ms（100 Hz）。上限受 RX 序列埠限制：一行約 490 bytes，921600 baud
// 約每秒 180 行，超過就會開始累加 RX 端的 queue_full_drop。
// 呼吸頻段 0.15~0.4 Hz，100 Hz 已綽綽有餘；要量心跳也足夠。
#define SEND_INTERVAL_MS 10


// ===== 封包內容 =====
// magic 讓 RX 確認這是我們的封包；seq 讓 PC 端算出空中遺失。
// RX 端（firmware_rx.ino）有同樣的定義，兩邊需一致。
#define CSI_PKT_MAGIC 0x31495343UL  // 記憶體中為 "CSI1"

typedef struct __attribute__((packed)) {
  uint32_t magic;
  uint32_t seq;      // 從 1 起算，0 保留給「未知」
} csi_pkt_t;

static const uint8_t BROADCAST_ADDR[6] = {0xff, 0xff, 0xff, 0xff, 0xff, 0xff};

uint32_t tx_seq       = 0;  // 已成功交給 ESP-NOW 的封包數
uint32_t tx_err       = 0;  // esp_now_send 回傳錯誤（多為內部佇列滿）
uint32_t last_report_seq = 0;


static void fatal(const char *what, esp_err_t err) {
  Serial.printf("[Error] %s 失敗：%s\n", what, esp_err_to_name(err));
  while (true) delay(1000);
}


void setup() {
  Serial.begin(921600);
  Serial.println("\n[ESP32-C5] CSI TX (ESP-NOW broadcast)");

  // WiFi.mode() 會初始化並啟動 Wi-Fi；不呼叫 WiFi.begin()，TX 不連任何 AP
  WiFi.mode(WIFI_STA);

#if WIFI_USE_5G
  WiFi.setBandMode(WIFI_BAND_MODE_5G_ONLY);
#else
  WiFi.setBandMode(WIFI_BAND_MODE_2G_ONLY);
#endif

  esp_err_t err = esp_wifi_set_country_code(WIFI_COUNTRY, false);
  if (err != ESP_OK) {
    Serial.printf("[Warn] 無法設定國碼 %s：%s\n", WIFI_COUNTRY, esp_err_to_name(err));
  }

  // 協定與頻寬：發射格式由下方 ESP-NOW rate config 決定（HT20），
  // 這裡確保 11n 有開、且不會用 40MHz / 11ax。
  wifi_protocols_t protocols = {
      .ghz_2g = WIFI_PROTOCOL_11B | WIFI_PROTOCOL_11G | WIFI_PROTOCOL_11N,
      .ghz_5g = WIFI_PROTOCOL_11A | WIFI_PROTOCOL_11N | WIFI_PROTOCOL_11AC,
  };
  err = esp_wifi_set_protocols(WIFI_IF_STA, &protocols);
  if (err != ESP_OK) {
    Serial.printf("[Warn] 無法設定協定：%s\n", esp_err_to_name(err));
  }
  wifi_bandwidths_t bw = { .ghz_2g = WIFI_BW_HT20, .ghz_5g = WIFI_BW_HT20 };
  err = esp_wifi_set_bandwidths(WIFI_IF_STA, &bw);
  if (err != ESP_OK) {
    Serial.printf("[Warn] 無法鎖定 20MHz：%s\n", esp_err_to_name(err));
  }

  // 關閉省電：否則射頻會間歇關閉，送出時間不均勻
  WiFi.setSleep(false);

  err = esp_wifi_set_channel(CSI_CHANNEL, WIFI_SECOND_CHAN_NONE);
  if (err != ESP_OK) fatal("設定通道", err);

  // 換成固定 MAC，RX 才知道要收誰。失敗時退回出廠 MAC，需手動填到 RX 的 TX_MAC。
  err = esp_wifi_set_mac(WIFI_IF_STA, TX_MAC);
  if (err != ESP_OK) {
    Serial.printf("[Warn] 無法設定 TX MAC：%s，將使用出廠 MAC，"
                  "請把下面印出的 MAC 填入 firmware_rx.ino 的 TX_MAC\n",
                  esp_err_to_name(err));
  }
  uint8_t mac[6];
  esp_wifi_get_mac(WIFI_IF_STA, mac);
  Serial.printf("[TX] MAC %02x:%02x:%02x:%02x:%02x:%02x\n",
                mac[0], mac[1], mac[2], mac[3], mac[4], mac[5]);

  err = esp_now_init();
  if (err != ESP_OK) fatal("esp_now_init", err);

  esp_now_peer_info_t peer = {};
  memcpy(peer.peer_addr, BROADCAST_ADDR, 6);
  peer.channel = 0;            // 0 = 用目前通道（上面已設定）
  peer.ifidx   = WIFI_IF_STA;
  peer.encrypt = false;        // 廣播不能加密
  err = esp_now_add_peer(&peer);
  if (err != ESP_OK) fatal("esp_now_add_peer", err);

  // 【關鍵】ESP-NOW 預設用 legacy 速率（2.4G 為 11b 1Mbps、5G 為 11a 6Mbps），
  // RX 只會量到 LLTF，長度與佈局都和 HT20 不同（monitor.py 會整幀丟棄）。
  // 指定 HT20 MCS0：RX 量到的是 HT-LTF，114 bytes / 57 條，和原本路由器架構的佈局相同，
  // monitor.py 與分析工具不用改子載波索引。MCS0 是最穩健的調變，抗干擾最好。
  esp_now_rate_config_t rate = {};
  rate.phymode = WIFI_PHY_MODE_HT20;
  rate.rate    = WIFI_PHY_RATE_MCS0_LGI;
  rate.ersu    = false;
  rate.dcm     = false;
  err = esp_now_set_peer_rate_config(BROADCAST_ADDR, &rate);
  if (err != ESP_OK) fatal("esp_now_set_peer_rate_config", err);

  Serial.printf("[Link] Channel %d (%s), HT20 MCS0, %d ms/封包 (%d Hz)\n",
                CSI_CHANNEL, WIFI_USE_5G ? "5GHz" : "2.4GHz",
                SEND_INTERVAL_MS, 1000 / SEND_INTERVAL_MS);
  Serial.println("[Start] 開始發射");
}


void loop() {
  // vTaskDelayUntil 以「上次喚醒時間」為基準排程，不會因每輪執行時間而累積漂移，
  // 長期平均剛好是 SEND_INTERVAL_MS。
  static TickType_t last_wake = xTaskGetTickCount();
  vTaskDelayUntil(&last_wake, pdMS_TO_TICKS(SEND_INTERVAL_MS));

  csi_pkt_t pkt;
  pkt.magic = CSI_PKT_MAGIC;
  pkt.seq   = tx_seq + 1;

  // 廣播不等 ACK、不重傳：每個封包只送一次，時間間隔才會固定
  esp_err_t err = esp_now_send(BROADCAST_ADDR, (const uint8_t *)&pkt, sizeof(pkt));
  if (err == ESP_OK) {
    tx_seq++;
  } else {
    tx_err++;
  }

  // 每秒回報一次。TX 的序列埠不需要接 PC，這只是讓你接上時確認它在動。
  static uint32_t last_report = 0;
  if (millis() - last_report >= 1000) {
    last_report = millis();
    Serial.printf("[TX] seq %lu, 本秒 %lu 筆, 累計錯誤 %lu\n",
                  (unsigned long)tx_seq, (unsigned long)(tx_seq - last_report_seq),
                  (unsigned long)tx_err);
    last_report_seq = tx_seq;
  }
}
