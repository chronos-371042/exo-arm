# ARCHITECTURE

## 1. 全体の流れ

```
 SignalSource ──chunk──▶ OnlineDecoder ──IntentEstimate──▶ SafetySupervisor.gate_intent
 (REAL/RECORDED/        (因果フィルタ, 品質,            (信頼度・品質・持続性・手動優先)
  SYNTHETIC)             分類, OOD, 棄却)                      │ 確定意図
                                                              ▼
                                           IntentMapper (モード依存, STOP は写像しない)
                                                              │ RobotCommand
 手動入力 / キー ─────────────────────────────────────────────┤ (手動が優先, BCI プランを取消)
                                                              ▼
                       SharedAutonomyPlanner: 候補生成 (支援付き / 利用者のみ / 短縮) →
                       IK・軌道 → 安全監視 authorize_plan による計画全体の検査 → 最良計画
                                                              │ MotionPlan (付与 ID)
                                                              ▼
                       MotionExecutor: 1 設定点ごとに authorize → SafeCommand (HMAC)
                                                              │
                                     Transport.send (署名検証, 実機動作ロック) ─▶ Sim / Serial / UDP / MQTT / BLE
                                                              │
                                       Telemetry ◀────────────┘
                                          │
          SafetySupervisor.observe_telemetry (異常検知) / tick (ウォッチドッグ)
                                          │
                                   FeedbackBus (視覚 / 音 / 振動 / 記録)
```

制御ループ (`src/system.py`, 既定 100 Hz) の 1 周期:
1. ハートビート送信 (物理リンクのみ)、テレメトリ受信 → 異常検知 → フィードバック
2. デコーダ poll (4 Hz で判定) → 品質方針 → ゲート → 写像 → 計画・投入
3. 手動入力 (優先)
4. 安全監視 tick (ウォッチドッグ, 付与期限)。ACTIVE でなければ実行中プランを取消
5. 実行器 tick (設定点ごとの認可と送信)、遅延・停止の計測
6. 物理ステップ (シミュレーションのみ)

全モジュールは時計 (`core/clock.py`) を注入される。`VirtualClock` で閉ループを実時間の約 30 倍で
決定論的に回せる (評価・テスト)。`WallClock` で実時間実行 (CLI `--realtime`、実機)。

## 2. モジュール

### signal
* `SignalSource` 抽象: `start/stop/read`、`StreamInfo` (fs, ch 名, ch 種別, **origin**, device)、
  `StreamHealth` (接続状態, 受信数, 欠損数, 最終受信時刻)。`stall_timeout` で STALLED、例外で ERROR。
  タイムスタンプ / パケット番号の飛びから欠損を検出し `gap_samples` として下流に伝える。
* `SyntheticMISource`: 運動想起の生成モデル (下記 §4)。`paused` で回線断、再開時に欠損数を報告。
* `BrainFlowSource`: BrainFlow ボード。board ID から origin を決定 (synthetic / playback / 実機)。
* `file_source`: EDF (MNE), CSV (ヘッダで origin 宣言必須), `ArraySource` (記録再生, 実時間ペース可)。

### filter
* `design.py`: Butterworth バンドパス / HP / LP / ノッチを SOS で設計。`OnlineFilter` は状態 (zi) を
  保持する因果フィルタで、NaN を含むチャンクでも状態を壊さない。`settle_samples` で過渡区間を明示。
  ゼロ位相 `offline_filter` はオフライン可視化専用。
* `spectral.py`: FFT 振幅、Welch PSD、帯域パワー (delta…gamma, mu/beta)、ERD%。
* `quality.py`: EOG 回帰 (瞬目除去)、窓ごとの品質判定 (振幅・平坦・飽和は **生信号** で判定、
  筋電比、電源ノイズ比、欠損、瞬目残差、不良チャネル率、総合スコア)。除去できないノイズ → `ok=False`
  → デコーダは REJECT。

### calibration
* `protocol.py`: 安静ベースライン → 固視 → 手がかり → 想起 → 休止 (ランダム)。手がかりの時刻を
  ストリーム時刻で記録して `Recording` (イベント付き) を返す。
* `dataset.py`: エポック化 (前置パディング付き)、**試行 ID グループ化 CV**、セッション分割、リーク検査
  (`assert_no_leak`)、出典混在の拒否、クラス消失の検出。
* `profile.py`: `train_profile` (不良ch除外 → 個人品質閾値 → CV → 学習 → OOD 学習)、
  保存 (`models/<user>/<stamp>/`、pickle の SHA-256、ライブラリ版数の一致確認)、
  `UserProfile.adapt` (セッション適応)。
* `quality_calib.py`: キャリブレーションデータから個人の品質閾値 (中央値 + 5·MAD, 上限あり) と不良チャネル。
* `drift.py`: セッション間シフトの定量化 (平均共分散間の Riemann 距離 / セッション内分散)。

### decoder
* `pipelines.py`: `csp_lda`, `csp_svm` (確率は較正済み), `fbcsp_lda`, `mdm`, `tangent_space_lr`,
  `rc_mdm`, `rc_tangent_space_lr` (rest 平均による Riemann 再中心化)。全パイプラインの先頭は
  EOG 回帰 → ch 選択 → 因果バンドパス (エポックのパディング上で実行し、オンラインと同一の過渡条件)。
  ニューラルネットは実装していない (REPORT.md §7)。
* `ood.py`: 学習時のクラス平均共分散への最小 Riemann 距離の対数を z 化。未知の信号状態を REJECT。
* `online.py`: リングバッファ → 判定 (§3 の棄却順序) → `IntentEstimate`
  (intent, confidence, probabilities, quality, timestamp, window_end_time, latency, origin, reject_reason)。
  `begin_adaptation` でラベルなし安静ベースラインからのセッション適応 (プロファイルの複製を適応)。
* `mapping.py`: 少数の分離可能な精神状態 → モード依存の指令。STOP / REJECT への写像は構築時に拒否。

EEG で区別できるのは 2–3 状態 (rest / 左手 / 右手、データによっては足・舌) が現実的であり、
11 種の `RobotCommand` を直接分類する設計にはしていない。モード (planar / vertical / grasp) を
切り替えて同じ少数の状態を別の指令に割り当てる。

### kinematics
* `arm.py`: 設定ファイル (`configs/arm.yaml`) から URDF 形式の関節連鎖を生成。FK、幾何ヤコビアン、
  可操作度と特異点判定、**解析 IK** (yaw–pitch–pitch の全解、制限内・非干渉・seed に最も近い解) +
  DLS 数値 IK、カプセル近似の自己干渉とテーブル干渉、作業空間サンプリングと到達判定。
* `trajectory.py`: 台形速度プロファイル (多関節同期)、直交空間直線軌道 (IK 連続性検査)、
  設定点リミッタ (離散時間の停止距離式による速度・加速度制限)。
* `urdf.py`: URDF 出力 / 読込 (外部アームを URDF で記述して差し替え可能)。

### safety
SAFETY.md を参照。`states.py` (遷移表)、`supervisor.py` (署名、ゲート、認可、監視、停止)、
`stop_input.py` (独立停止入力のファンイン)。

### autonomy
* `goals.py`: 物体位置を目標候補とするベイズ目標推定 (指令方向と目標方向の整合度で事後確率を更新)。
* `planner.py`: 候補生成 (支援付き: 目標方向とのブレンド α ≤ 0.7、利用者のみ、短縮ステップ)、
  把持シーケンス (開く → 上方 6 cm → 接近 → 閉じる → 7 cm 持ち上げ)、指先のテーブル間隙を確保する
  把持高さ探索、各候補を IK・軌道化し安全監視の計画検査を通ったものから選択。
* `executor.py`: 計画を設定点ごとに認可して送信。1 点でも拒否されれば取り消して減速停止。

自律は「候補の生成と選択」までであり、実行の可否は常に安全監視が決める。

### transport / hardware
HARDWARE.md を参照。

### simulator
* `model.py`: `ArmSpec` から MJCF を生成 (アームと同一の寸法・質量・関節範囲)。テーブル、物体 3 個、
  指のスライド関節とタッチセンサ。
* `sim.py`: MuJoCo 4.1 で 500 Hz の PD + 重力補償フィードフォワードによるサーボ、トルク飽和、
  指令の署名検証と有効期限 (切れたら保持)、故障注入 (固着、弱いモータ、エンコーダ雑音 / NaN /
  オフセット、テレメトリ断、外力)、把持判定 (指の接触 + 持ち上げ 1 cm)、オフスクリーン描画。

### feedback
`FeedbackBus` に状態・意図・確信度・把持・完了・故障を発行。シンク: 記録、コンソール、
音 (macOS `afplay` によるイヤコン)、振動 (`HapticDevice` インタフェース。実デバイス未接続)。
`sensors.py` に力 / 圧力 / 触覚アレイの抽象と、シミュレータの指先タッチによる実装。

### evaluation
`datasets.py` (取得・読込)、`offline.py` (オフライン評価)、`online_replay.py` (記録信号を
オンライン経路 + 実際の安全ゲートで再生)、`closed_loop.py` (合成信号 + シミュレータの閉ループ、
停止・故障キャンペーン)、`metrics.py`。

## 3. 棄却の順序 (OnlineDecoder.decide)

ストリーム状態 → データ不足 (フィルタ整定) → 品質 → (適応中) → 分類 → OOD → 信頼度 → マージン。
OOD は分類確率に関係なく適用する (分類器は未知入力に過信するため)。

## 4. 合成信号モデル

* 16 EEG ch (10-10 の運動野周辺) + VEOG, HEOG, EMG, 250 Hz。
* 4 つの皮質源 (左右運動野・中心・後頭) を被験者固有の混合行列で頭皮へ投影、1/f 背景雑音。
* 運動想起: 対側運動野の mu/beta を ERD (深さ 0.55 ± 0.25)、同側でわずかに ERS。足は中心源。
* セッション: 電極ゲインと律動パワーが変化 (ドリフト)。`run` で同一セッション内の独立雑音系列。
* アーチファクト: 瞬目、サッカード、筋電バースト、電極ポップ、飽和、平坦、NaN、断線 (pause)。

これは前処理・棄却・安全経路を決定論的に試験するためのモデルであり、
**合成データの精度は実 EEG の解読性能について何も示さない**。

## 5. 設計判断

* **因果性**: オンライン経路は全て因果 IIR。学習時もエポックの前置パディング上で同じ因果フィルタを
  通すため、学習とオンラインで位相・過渡が一致する。
* **リーク防止**: 窓は試行 ID 単位でまとめて分割 (重なり窓が学習・検証に跨らない)。
  不良ch検出・品質閾値・EOG 係数・OOD は学習 fold 内でのみ推定。セッション適応は検証ランと
  重ならない rest 区間のみを使う。
* **出典の厳密な区別**: `SignalOrigin` を型として全段に伝搬。混在の拒否、出典ラベル付き出力。
* **棄却優先**: 不確かなら動かさない。棄却は指令を生まず、ゲートの持続性カウンタも消去する。
* **独立 STOP**: STOP は分類器の出力空間に存在しない。
* **設定駆動**: アーム形状・関節・制限・安全閾値・フィルタ・デコーダは YAML。
