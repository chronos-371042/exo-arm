# HARDWARE — 機器抽象・通信・検証状態

> **このリポジトリで物理機器に対して動作確認したものは一つもない。** 下表の「検証」は
> ソフトウェア擬似デバイスまたは BrainFlow Synthetic Board に対するものである。
> マイコン用ファームウェアは含まれていない。実機への動作命令は既定で無効 (SAFETY.md §5)。

## 1. 機器と状態 (`src/hardware/devices.py`, `exoarm info`)

| 機器 | 想定役割 | ホスト側経路 | 状態 |
|---|---|---|---|
| M5Stack AtomS3 (ESP32-S3) | アーム制御マイコン (プロトコル終端・サーボ駆動) | Serial / UDP / MQTT / BLE | 未検証。ファーム未実装 |
| M5Stack ATOMIC Motion Base v1.2 | AtomS3 から I2C で駆動するサーボドライバ | (AtomS3 経由) | 未検証。I2C アドレス・レジスタ・パルス範囲・電源容量は公式資料で確認が必要 |
| Cardputer Zero Lite | 手動操作 / ソフト停止入力のコンソール | UDP / BLE / Serial | 未検証。製品仕様を確認できていない |
| Raspberry Pi Pico | 独立停止ボタン / ハードウェアウォッチドッグ (電源リレー駆動) | Serial | 未検証。未実装 |
| OpenBCI Cyton / Ganglion | EEG アンプ | BrainFlow | 未検証 (BrainFlow Synthetic Board のみ確認) |
| 外部アーム | アクチュエータ | 任意 + URDF | 未検証。URDF で形状を差し替え可能 |

`ServoMap` は関節角 → サーボパルス幅 (既定 500–2500 µs, 向き・ゼロ点補正) の変換と範囲検査を提供する
(単体テストのみ)。実際のパルス範囲は使用サーボのデータシートに合わせて設定すること。

## 2. トランスポートの検証状態 (`src/transport/`)

| トランスポート | 内容 | 検証 |
|---|---|---|
| `SimTransport` | プロセス内 MuJoCo シミュレータ | 統合テスト・閉ループ評価で使用 |
| `SerialTransport` | pyserial + SLIP 枠 | POSIX 疑似端末上の `FakeServoDevice` と往復確認 (USB CDC と同じ pyserial 経路)。実マイコン未検証 |
| `UdpTransport` | 1 データグラム = 1 フレーム | localhost の `FakeServoDevice` と往復確認、テレメトリ専用モード確認。実 Wi-Fi 未検証 |
| `MqttTransport` | paho-mqtt, `<prefix>/cmd`, `<prefix>/tel`, QoS 0 | **未検証** (ブローカ・デバイスなし) |
| `BleTransport` | bleak, GATT write-without-response + notify, SLIP 枠 | **未検証** (周辺機器なし) |
| `FaultInjectingTransport` | 遅延・損失・断線の注入 | 故障注入評価で使用 |

物理トランスポートの共通動作:
* 送信前に `SafeCommand` の署名・期限・シーケンスを検証。
* `actuation_enabled=False` (既定) では **指令フレームを一切送らない** (動作・保持・停止とも)。
  ハートビートのみ送信し、テレメトリ受信 (監視) は可能。
* ハートビート `EXH1` を 5 Hz で送信。

## 3. ワイヤプロトコル (`src/transport/protocol.py`)

リトルエンディアン、末尾に CRC-32 (zlib, 本体全体)。

| フレーム | 構成 |
|---|---|
| COMMAND | `'EXC1'` u32 seq, f64 t, f64 expires_in, u8 kind, u8 n, n×f32 q [rad], n×f32 qd [rad/s], f32 gripper [0..1], u32 crc |
| TELEMETRY | `'EXT1'` u32 seq, f64 t, u8 flags, u8 n, n×f32 q, n×f32 qd, f32 gripper, u32 crc |
| HEARTBEAT | `'EXH1'` u32 seq, f64 t, u32 crc |

* kind: 0 = motion, 1 = hold, 2 = stop。flags: bit0 故障, bit1 指令タイムアウト, bit2 デバイス側停止入力。
* シリアル / BLE はバイト列を SLIP (0xC0 区切り, 0xDB エスケープ) で枠付け。UDP / MQTT は 1 メッセージ 1 フレーム。

### ファームウェアに求める要件 (未実装)

`FakeServoDevice` (`src/hardware/fake_device.py`) がこの要件のソフトウェア上の参照モデル:

1. CRC 不一致・magic 不一致のフレームを破棄。
2. seq が単調増加しない指令を破棄 (再送・巻き戻り防止)。
3. 受信時刻 + `expires_in` までに次の有効指令が来なければ **現在位置で保持** (または脱力)。
4. ハートビート途絶でも同様に保持し、外部ウォッチドッグで電源リレーを開く。
5. 速度制限を独立に適用 (ホストの制限と二重化)。
6. 物理非常停止の状態を flags bit2 で報告 (停止そのものは配線で行う)。
7. 定周期 (100 Hz 目安) でテレメトリを送信。

## 4. 推奨構成 (未検証の設計案)

```
 Mac (exoarm) ──USB/UDP──▶ AtomS3 ──I2C──▶ Motion Base ──PWM──▶ サーボ
      │                       ▲                                 ▲
      └──Serial──▶ Pico ──────┼── ハートビート監視 ──▶ リレー ──┘ (サーボ電源)
                              │
 物理 E-stop (NC 接点) ───────┴──────────────────────▶ リレーコイル直列 (配線で遮断)
```

* サーボ電源はリレー / コンタクタ経由とし、E-stop はそのコイル回路に直列 (ソフトウェアを経由しない)。
* EEG アンプ (OpenBCI) とアームの電源・グランドは分離する。**電極を人体に直接接続する回路は扱わない**。
* 人体装着状態での駆動試験は行わない。

## 5. 実機を接続する前のチェックリスト

- [ ] 物理 E-stop が電源を遮断することをアーム単体 (人体なし) で確認
- [ ] ファームウェアが §3 の要件 1–7 を満たすことを単体で確認 (擬似ホストから不正フレーム・期限切れ・ハートビート断)
- [ ] `exoarm run --transport ... ` (動作ロック有効のまま) でテレメトリ・関節範囲・向きを確認
- [ ] `configs/arm.yaml` の関節範囲・速度・加速度を実機の機械的制限より内側に設定
- [ ] 追従誤差・ストール閾値を実機で再調整
- [ ] その後にのみ `enable_actuation: true` + `--enable-hardware-actuation` + 確認文入力
