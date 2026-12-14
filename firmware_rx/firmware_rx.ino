#include <WiFi.h>
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"

// ===== ESP32-C5 CSI 接收端 (RX) =====
// 搭配 firmware_tx（另一片 ESP32-C5）使用：TX 以 ESP-NOW 定頻廣播，RX 量每個封包的 CSI。
// 需要 arduino-esp32 3.3.0 以上（ESP-IDF 5.5），開發板選「ESP32C5 Dev Module」。
// C5 的 CSI 設定結構、rx_ctrl 欄位與緩衝區佈局都和 S3 不同，S3 版不能直接燒。
//
// 與路由器版的差異：RX 不連任何 AP，改用混雜模式（promiscuous）在固定通道上聽，
// 只收 TX_MAC 送來的封包。不再需要 SSID/密碼、TCP 敲門或 ping。
#if !CONFIG_IDF_TARGET_ESP32C5
#error "此韌體僅適用 ESP32-C5（S3 版請用 ESP32-CSI 專案的 firmware.ino）"
#endif


// ===== 連線參數（必須與 firmware_tx.ino 完全一致）=====
// 0 = 2.4 GHz，1 = 5 GHz。必須固定單一頻段與通道：換頻段的話波長、子載波間距全變，
// 前後錄的資料就不能比。
#define WIFI_USE_5G 1

#if WIFI_USE_5G
#define CSI_CHANNEL 36
#else
#define CSI_CHANNEL 11
#endif

#define WIFI_COUNTRY "TW"

// 只收這個來源位址的封包。TX 開機時會把自己的 MAC 設成這個值；
// 若 TX 的序列埠顯示設定失敗，請改填 TX 印出的出廠 MAC。
static const uint8_t TX_MAC[6] = {0x1a, 0x00, 0x00, 0x00, 0x00, 0x00};

// TX 封包內容（與 firmware_tx.ino 相同）
#define CSI_PKT_MAGIC 0x31495343UL  // "CSI1"

typedef struct __attribute__((packed)) {
  uint32_t magic;
  uint32_t seq;
} csi_pkt_t;

// 多久沒收到 TX 封包就在序列埠提醒（monitor.py 會把 [RX] 開頭的行顯示出來）
#define TX_SILENCE_WARN_MS 1000
// 開機後一直沒收到 TX 時，每隔多久提醒一次
#define TX_WAIT_REMIND_MS  3000


// ===== CSI 事件佇列 =====
// CSI 回呼跑在 Wi-Fi driver task 的 context，阻塞式序列埠寫入（一行約 490 bytes、
// @921600 baud 需 ~5ms）會卡住該任務，導致 Wi-Fi 驅動不再把後續 CSI 事件送進來——
// 而且這種「事件根本沒進到回呼」的損失在 PC 端完全偵測不到。
//
// 所以回呼只負責把資料丟進佇列（非阻塞），由 loop() 排空並輸出。
// 佇列滿代表序列埠追不上，此時明確計數為 queue_full_drop——損失變成可量測的數字。
//
// C5 的 len 依封包型別而定（ESP-IDF 文件）：HT20/VHT20 為 114 bytes（57 條），
// STBC 228、HT40 234、HE20 490。TX 送的是 HT20，預期只會收到 114，但上限放寬到能容納
// HE20，讓非預期型別仍能送到 PC 端被統計出來，而不是在這裡被默默當成長度異常。
#define CSI_MAX_LEN   512
#define CSI_QUEUE_LEN 24    // 24 * ~528 bytes ≈ 12.7KB（C5 有 384KB SRAM，足夠）

typedef struct {
  uint32_t seq;       // RX 事件序號，PC 端據此偵測 RX→PC 傳輸中遺失的行
  uint32_t esp_us;    // rx_ctrl.timestamp：封包抵達時的 RX 本地時間（微秒，約 71.6 分鐘回捲）
  uint32_t tx_seq;    // TX 封包序號，PC 端據此算出端到端（含空中）遺失；0 = 讀不到
  uint16_t len;
  int8_t   rssi;
  uint8_t  bb_format; // rx_ctrl.cur_bb_format：1=11a/g 2=HT 3=VHT 4~7=HE
  uint8_t  channel;
  uint8_t  second;    // 0=無次通道（20MHz），1=above，2=below
  uint8_t  first_word_invalid;
  int8_t   buf[CSI_MAX_LEN];
} csi_item_t;

QueueHandle_t csi_queue = NULL;

// 這些計數器由回呼（Wi-Fi task）寫入、loop 讀取，故標為 volatile
volatile uint32_t csi_seq          = 0;  // 進入回呼且通過檢查的事件總數
volatile uint32_t queue_full_drop  = 0;  // 因佇列滿而丟棄（序列埠追不上）
volatile uint32_t oversize_drop    = 0;  // 因長度異常而丟棄
volatile uint32_t invalid_drop     = 0;  // 硬體標記 CSI 無效（rx_channel_estimate_info_vld=0）
volatile uint32_t last_tx_rx_ms    = 0;  // 最近一次收到 TX 封包的時間
volatile bool     tx_seen          = false;


// 從 ESP-NOW 封包內容找出 TX 序號。
// payload 是 802.11 MAC header 之後的內容；ESP-NOW 使用者資料前面還有
// category/OUI/random/element header 等約 15 bytes。直接搜尋 magic，
// 不寫死偏移量，ESP-NOW 版本改了格式也不受影響。
static uint32_t find_tx_seq(const uint8_t *payload, uint16_t payload_len) {
  if (payload == NULL) return 0;
  uint16_t limit = payload_len < 64 ? payload_len : 64;
  for (uint16_t off = 0; off + sizeof(csi_pkt_t) <= limit; off++) {
    csi_pkt_t pkt;
    memcpy(&pkt, payload + off, sizeof(pkt));  // 不可直接轉型讀取：位址可能未對齊
    if (pkt.magic == CSI_PKT_MAGIC) return pkt.seq;
  }
  return 0;
}


// CSI 回呼：只做最小工作量，絕不阻塞
void _wifi_csi_cb(void *ctx, wifi_csi_info_t *data) {
  // 混雜模式下同通道上所有裝置的封包都會進來。只要 TX 的：其他裝置的封包走的是
  // 不同路徑，混進來會讓同一個子載波的時間序列在多條通道之間跳動。
  // 這類封包是刻意過濾，不算丟失，故不計數也不佔序號。
  if (memcmp(data->mac, TX_MAC, 6) != 0) {
    return;
  }
  last_tx_rx_ms = millis();
  tx_seen = true;

  // C5 的硬體會自報這筆通道估計是否有效（ESP-IDF 文件：為 0 時 CSI 無效）
  if (!data->rx_ctrl.rx_channel_estimate_info_vld) {
    invalid_drop++;
    return;
  }

  uint16_t len = data->len;

  // 長度異常直接丟棄，保護晶片不當機
  if (len == 0 || len > CSI_MAX_LEN) {
    oversize_drop++;
    return;
  }

  csi_item_t item;
  item.seq                = ++csi_seq;
  item.esp_us             = data->rx_ctrl.timestamp;
  item.tx_seq            = find_tx_seq(data->payload, data->payload_len);
  item.len                = len;
  item.rssi               = data->rx_ctrl.rssi;
  item.bb_format          = data->rx_ctrl.cur_bb_format;
  item.channel            = data->rx_ctrl.channel;
  item.second             = data->rx_ctrl.second;
  item.first_word_invalid = data->first_word_invalid;
  memcpy(item.buf, data->buf, len);

  // 逾時 0：佇列滿就立刻放棄並計數，絕不在此等待
  if (xQueueSend(csi_queue, &item, 0) != pdTRUE) {
    queue_full_drop++;
  }
}


// 由 loop() 呼叫，把佇列內的 CSI 格式化後輸出
// 行格式：CSI_V6,<seq>,<len>,<rssi>,<bb_format>,<dropped>,<channel>,<second>,<fwi>,<esp_us>,<tx_seq>,<csi...>
//   seq       = RX 事件序號，PC 端比對跳號即知 RX→PC 傳輸中遺失了幾行
//   dropped   = RX 端累計丟棄數（佇列滿 + 長度異常 + 硬體標記無效）
//   bb_format = rx_ctrl.cur_bb_format（C5 的 rx_ctrl 沒有 sig_mode）
//   fwi       = first_word_invalid，1 表示前 4 bytes（前兩條子載波）因硬體限制無效
//   esp_us    = 封包抵達的 RX 端時間（微秒，V5 起）。PC 端時間戳是在 monitor.py 畫圖迴圈裡
//               才蓋的，樣本一批一批到，不能代表真正的取樣時刻；這個欄位才是。
//   tx_seq    = TX 封包序號（V6 新增），PC 端比對跳號即知端到端遺失；0 表示讀不到
//   （V5 是路由器版：有 esp_us、沒有 tx_seq。兩個欄位的位置與 V5 相容。）
// 回傳是否有輸出任何資料，供 loop 決定要不要讓出 CPU
bool drain_csi_queue() {
  static char line_buf[4096];
  csi_item_t item;
  bool any = false;

  while (xQueueReceive(csi_queue, &item, 0) == pdTRUE) {
    any = true;
    uint32_t dropped = queue_full_drop + oversize_drop + invalid_drop;
    int pos = 0;
    pos += sprintf(line_buf + pos, "CSI_V6,%lu,%u,%d,%u,%lu,%u,%u,%u,%lu,%lu",
                   (unsigned long)item.seq, (unsigned)item.len,
                   (int)item.rssi, (unsigned)item.bb_format,
                   (unsigned long)dropped, (unsigned)item.channel,
                   (unsigned)item.second, (unsigned)item.first_word_invalid,
                   (unsigned long)item.esp_us, (unsigned long)item.tx_seq);
    for (int i = 0; i < item.len; i++) {
      pos += sprintf(line_buf + pos, ",%d", item.buf[i]);
    }
    Serial.println(line_buf);
  }
  return any;
}


void setup() {
  Serial.begin(921600); // 高速鮑率，大幅提升傳輸吞吐量
  Serial.println("\n[ESP32-C5] CSI RX (ESP-NOW from C5 TX / 921600 baud)");

  // WiFi.mode() 會啟動 Wi-Fi；不呼叫 WiFi.begin()，RX 不連任何 AP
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

  // 【關閉 Wi-Fi 省電】否則射頻會間歇關閉，TX 的封包在那段時間直接收不到，
  // 樣本間隔變得不均勻，而 Welch PSD 與 Butterworth 濾波都假設均勻取樣。
  WiFi.setSleep(false);

  // 混雜模式：RX 沒有連線，要靠它才能保證收到 TX 的廣播封包並觸發 CSI。
  // 過濾器只放行管理幀（ESP-NOW 是 action frame），減少 Wi-Fi task 的負擔；
  // 實際來源過濾在 CSI 回呼裡以 TX_MAC 進行。
  wifi_promiscuous_filter_t filter = { .filter_mask = WIFI_PROMIS_FILTER_MASK_MGMT };
  esp_wifi_set_promiscuous_filter(&filter);
  ESP_ERROR_CHECK(esp_wifi_set_promiscuous(true));

  err = esp_wifi_set_channel(CSI_CHANNEL, WIFI_SECOND_CHAN_NONE);
  if (err != ESP_OK) {
    Serial.printf("[Error] 設定通道 %d 失敗：%s\n", CSI_CHANNEL, esp_err_to_name(err));
    while (true) delay(1000);
  }
  Serial.printf("[Link] Channel %d (%s), 等待 TX %02x:%02x:%02x:%02x:%02x:%02x\n",
                CSI_CHANNEL, WIFI_USE_5G ? "5GHz" : "2.4GHz",
                TX_MAC[0], TX_MAC[1], TX_MAC[2], TX_MAC[3], TX_MAC[4], TX_MAC[5]);


  // C5 的 CSI 設定與 S3 完全不同（S3 是 lltf_en/htltf_en...，C5 是逐型別開關）。
  // 每個封包只會帶一種 LTF，不像 S3 會把 LLTF 與 HT-LTF 串在一起。
  //
  // - TX 以 HT20 MCS0 發射，故只需 ht20；vht 一併開著，佈局相同（ESP-IDF 文件：
  //   VHT 與 HT 的子載波索引、總長度一致），萬一 TX 改用 VHT20 也能收。
  // - legacy 關閉：11a/g 封包只有 LLTF，長度 106、佈局不同。TX 若沒成功套用
  //   HT20 速率（退回 legacy），會在這裡完全收不到——見 README 疑難排解。
  // - force_lltf 關閉：開啟後改為只取 LLTF（52 條可用），比 HT-LTF 的 56 條少。
  // - ht40、HE（su/mu/dcm/beamformed）關閉：TX 不會送這些格式。
  wifi_csi_config_t csi_config = {
      .enable                   = true,
      .acquire_csi_legacy       = false,
      .acquire_csi_force_lltf   = false,
      .acquire_csi_ht20         = true,
      .acquire_csi_ht40         = false,
      .acquire_csi_vht          = true,
      .acquire_csi_su           = false,
      .acquire_csi_mu           = false,
      .acquire_csi_dcm          = false,
      .acquire_csi_beamformed   = false,
      .acquire_csi_he_stbc_mode = 2,
      .val_scale_cfg            = 0,
      .dump_ack_en              = false,
      .lltf_bit_mode            = 0,
      .reserved                 = 0,
  };
  ESP_ERROR_CHECK(esp_wifi_set_csi_config(&csi_config));

  // 佇列必須在註冊回呼之前建好，否則第一個事件就會寫到 NULL
  csi_queue = xQueueCreate(CSI_QUEUE_LEN, sizeof(csi_item_t));
  if (csi_queue == NULL) {
    Serial.println("[Error] CSI 佇列建立失敗（記憶體不足）");
    while (true) delay(1000);
  }
  Serial.printf("[Queue] CSI 佇列 %d 筆 x %u bytes = %u bytes\n",
                CSI_QUEUE_LEN, (unsigned)sizeof(csi_item_t),
                (unsigned)(CSI_QUEUE_LEN * sizeof(csi_item_t)));

  ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(&_wifi_csi_cb, NULL));

  // 啟動 CSI 底層引擎（放在設定與回呼都就緒之後）
  ESP_ERROR_CHECK(esp_wifi_set_csi(true));

  Serial.println("[Start] CSI capture active, listening for TX...");
}


void loop() {
  // 每輪先盡量排空 CSI 佇列。這是 loop 最重要的工作——排得不夠快佇列就會滿，
  // 進而累加 queue_full_drop。
  bool drained = drain_csi_queue();

  // TX 狀態提示：只在狀態改變時印一次，避免洗版。
  // 以 [RX] 開頭，monitor.py 會把這些行顯示在終端機（不會寫進 CSV）。
  static bool announced = false;
  static bool silent    = false;
  if (!tx_seen) {
    // 從沒收到過 TX：第一次對收最常見的狀況，沒有提示的話畫面會一片空白、看不出原因。
    // 注意：CSI 回呼只對 HT/VHT 封包觸發，TX 若退回 legacy 速率也會落在這裡。
    static uint32_t last_remind = 0;
    if (millis() - last_remind >= TX_WAIT_REMIND_MS) {
      last_remind = millis();
      Serial.printf("[RX] 尚未收到 TX 封包（開機 %lu 秒）。請確認：TX 有電且序列埠顯示每秒約 100 筆、"
                    "兩邊 CSI_CHANNEL 相同（目前 %d）、TX 開機印出的 MAC 等於 RX 的 TX_MAC\n",
                    (unsigned long)(millis() / 1000), CSI_CHANNEL);
    }
  } else {
    // 先讀時間戳再取 millis()：反過來的話，回呼若剛好在兩者之間更新時間戳，
    // 相減會下溢成極大值而誤報靜默
    uint32_t last  = last_tx_rx_ms;
    uint32_t since = millis() - last;
    if (!announced) {
      announced = true;
      Serial.println("[RX] 已收到 TX 封包");
    } else if (!silent && since > TX_SILENCE_WARN_MS) {
      silent = true;
      Serial.printf("[RX] 警告：已 %lu ms 沒收到 TX 封包（TX 斷電或通道不一致？）\n",
                    (unsigned long)since);
    } else if (silent && since < TX_SILENCE_WARN_MS) {
      silent = false;
      Serial.println("[RX] TX 封包恢復");
    }
  }

  // 只在「這輪沒東西可輸出」時才讓出 CPU。
  // 無條件 vTaskDelay(1) 會讓每一行都額外付 1ms：實測樣本間隔中位數
  // 由 5.00ms 變成 6.00ms、fps 由 85 掉到 76（約 -11%）。
  // 忙碌時不必讓出，因為 Serial.write 在緩衝區滿時本身就會讓出。
  if (!drained) {
    vTaskDelay(1);
  }
}
