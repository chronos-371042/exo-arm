# EXO ARM — Neural Interface System v0.1

非侵襲 BCI (EEG/EOG/EMG) から運動意図を推定し、外付けの第三のロボットアームを
**安全監視下で** 制御するための研究開発基盤。信号取得 → 因果フィルタ → 品質判定 →
意図推定 (棄却付き) → 共有自律 → 運動計画 / 逆運動学 → 安全監視 → 通信 / 物理シミュレータ →
フィードバック、までを一つのローカル Python パッケージとして実装している。

> **重要**
> * 本リポジトリの数値のうち「SYNTHETIC」と表示されたものは合成信号での結果であり、
>   実際の脳波解読性能を示さない。実データ (公開データセット) の結果は [REPORT.md](REPORT.md) を参照。
> * 実機への動作命令送信は初期設定で無効。実機には **配線レベルの物理非常停止** が必須であり、
>   ソフトウェア停止はその代替ではない ([SAFETY.md](SAFETY.md))。
> * 人体に装着した状態での実機駆動、人体への電気刺激は対象外 (実装していない)。
> * 実機ドライバ / ファームウェア / 実通信は **未検証** ([HARDWARE.md](HARDWARE.md))。
>
> 現状の要点は [STATUS.md](STATUS.md) にまとめている。

## 動作環境

* macOS (Apple Silicon) で開発・検証。Python 3.12、完全ローカル実行 (外部 AI API・クラウド不要)。
* 依存は `pyproject.toml` / `uv.lock` / `requirements.lock` で固定:
  numpy 2.5.5, scipy 1.18.1, scikit-learn 1.10.0, mne 1.13.2, pyriemann 0.12,
  brainflow 5.24.0, mujoco 4.1.0 (+ 任意: pyserial / paho-mqtt / bleak)。

```bash
cd /Applications/exo-arm
uv venv --python 3.12 && uv sync --all-extras
```

```bash
.venv/bin/exoarm info
```

```bash
.venv/bin/python -m pytest
```

テストは 118 件 (ユニット / 統合 / 故障注入 / CLI)。実機は不要。

## CLI

| コマンド | 内容 |
|---|---|
| `exoarm info` | バージョン、設定、実機動作の可否、機器ごとの検証状態 |
| `exoarm stream --source synthetic\|brainflow\|file` | 接続状態・欠損・品質・mu/beta パワーの監視 (出典ラベル付き) |
| `exoarm calibrate --user U` | 安静ベースライン + 運動想起試行 → 個人プロファイル保存 (trial 単位 CV 付き) |
| `exoarm run` | 閉ループ: 信号 → デコーダ → 安全監視 → 共有自律 → シミュレータ (またはトランスポート) |
| `exoarm faults` | 停止応答と故障注入キャンペーン (シミュレーション) |
| `exoarm evaluate offline\|replay\|closed-loop` | ベンチマーク → `results/*.json` |
| `exoarm dataset fetch physionet\|bnci2a --subjects 1-9` | 公開データセットの取得 (`datasets/`) |
| `exoarm urdf --out arm.urdf` | 設定ファイルから URDF を出力 |
| `exoarm render --out f.png [--demo grasp]` | オフスクリーン描画 |

例: 合成信号でキャリブレーションし、キーボードと BCI でシミュレータ上のアームを動かす。

```bash
.venv/bin/exoarm calibrate --source synthetic --user demo --trials 15
```

```bash
.venv/bin/exoarm run --profile models/demo --realtime --seconds 120 --imagery rest,right_hand,rest,left_hand
```

`run` 中のキー: `space` = STOP (独立停止入力, 脳波分類に依存しない), `u` 停止入力解除, `o` オペレータリセット,
`x` arm, `c` activate, `p` 一時停止 (READY), `w/s/a/d/r/f` 手動移動, `g` 把持, `t` 解放, `q` 終了。
STOP 後は `u` (解除) → `o` (リセット) → `x` → `c` の明示操作なしに再開しない。

非対話実行 (CI など) は `--script "0.5:x,0.6:c,1:d,3:space"` でキー入力を時刻指定できる。

### 3D 表示

* `--frames DIR` で実行中のシーンを PNG 連番に出力 (GUI 不要、検証済み)。
* `--view` は MuJoCo の対話ビューア。macOS では `mjpython` が必要で、uv 管理の Python では
  `DYLD_LIBRARY_PATH=$(.venv/bin/python -c "import sysconfig;print(sysconfig.get_config_var('LIBDIR'))")`
  を付けて起動する必要がある。**この開発環境 (GUI セッション外のサブプロセス) では MuJoCo 公式の最小例も
  `launch_passive` で segfault したため、`--view` は未検証**。Terminal.app からの起動で確認すること。

```bash
DYLD_LIBRARY_PATH=$(.venv/bin/python -c "import sysconfig;print(sysconfig.get_config_var('LIBDIR'))") .venv/bin/mjpython -m exoarm.cli run --view --realtime --manual-only
```

### 信号源

* `--source synthetic`: 本プロジェクトの運動想起シミュレータ (`SignalOrigin.SYNTHETIC`)。
  16ch EEG + VEOG/HEOG/EMG、mu/beta ERD、1/f 背景、瞬目・サッカード・筋電・ポップ・飽和・平坦・欠損の注入、
  セッション間ドリフト。
* `--source brainflow [--board-id N --serial-port ...]`: BrainFlow 経由。既定は BrainFlow Synthetic Board
  (SYNTHETIC 扱い。各 ch が大振幅の正弦波で EEG 品質判定に必ず落ちる — 接続経路の確認用)。
  OpenBCI 実機 (`--board-id 0` Cyton 等) は REAL 扱いだが **実機では未検証**。
* `--source file --path x.edf|x.csv [--origin recorded|real|synthetic]`: 記録済み信号。
  CSV はヘッダ `# origin=` が必須 (出典不明の信号は読み込まない)。

出典 (REAL / RECORDED / SYNTHETIC) はチャンク・エポック・プロファイル・推定結果まで伝搬し、
出典の混在したデータセットや、合成信号で作ったプロファイルを実信号に適用することは拒否される。

## ディレクトリ

```
src/                     → Python パッケージ exoarm
  core/        型 (Intent, RobotCommand, SignalOrigin, ...), 設定読込, 時計
  signal/      SignalSource 抽象, 合成 MI 信号, BrainFlow, EDF/CSV, リングバッファ
  filter/      因果 IIR (SOS) フィルタ, スペクトル, アーチファクト / 品質判定
  calibration/ 試行プロトコル, エポック化, リーク検査, プロファイル保存, 品質閾値, ドリフト
  decoder/     CSP/FBCSP/LDA/SVM/MDM/TS-LR パイプライン, OOD 検出, オンラインデコーダ, 意図→指令写像
  kinematics/  FK/IK/ヤコビアン/特異点/自己干渉/作業空間, 軌道, URDF 入出力
  safety/      状態機械, 安全監視 (署名付き指令), 停止入力
  autonomy/    目標推定, 共有自律プランナ, 実行器
  transport/   ワイヤプロトコル (CRC/SLIP), Sim/Serial/UDP/MQTT/BLE
  simulator/   MuJoCo モデル生成, 物理シミュレータ, 故障注入, 描画
  hardware/    機器プロファイル (全て未検証), サーボ写像, ソフトウェア擬似デバイス
  feedback/    フィードバックバス (視覚/音/振動インタフェース), 力・圧力・触覚センサ抽象
  evaluation/  データセット読込, オフライン評価, オンライン再生, 閉ループ評価, 指標
  system.py    全モジュールを結線する制御ループ
  cli.py       CLI
configs/   system.yaml (信号/フィルタ/品質/デコーダ/自律/ハード), arm.yaml (アーム形状・関節), safety.yaml
models/    個人プロファイル (git 管理外)
datasets/  公開データセット (git 管理外, docs/DATASETS.md)
results/   評価結果 JSON (REPORT.md の数値の出所)
tests/     pytest
docs/      DATASETS.md
```

## ドキュメント

* [STATUS.md](STATUS.md) — 現状のまとめ (結果の要点、直した問題、未検証事項、最初に試す手順)
* [ARCHITECTURE.md](ARCHITECTURE.md) — 構成、データフロー、各モジュールの設計判断
* [SAFETY.md](SAFETY.md) — 安全設計、状態遷移、停止経路、検証結果、限界
* [HARDWARE.md](HARDWARE.md) — 機器、ワイヤプロトコル仕様、検証状態、ファームウェア要件
* [REPORT.md](REPORT.md) — 技術報告 (実データ / 合成データの評価結果、既知の欠陥、未実装事項)
* [docs/DATASETS.md](docs/DATASETS.md) — 使用データセットとライセンス、前処理

## 再現

```bash
.venv/bin/exoarm dataset fetch bnci2a --subjects 1-9
```

```bash
.venv/bin/exoarm dataset fetch physionet --subjects 1-50
```

```bash
.venv/bin/exoarm evaluate offline --dataset bnci2a --subjects 1-9
```

```bash
.venv/bin/exoarm evaluate offline --dataset physionet --subjects 1-50
```

```bash
.venv/bin/exoarm evaluate replay --subjects 1-50
```

```bash
.venv/bin/exoarm evaluate closed-loop --seconds 180
```

REPORT.md の数値は PhysioNet 被験者 1–50 (除外リスト 88/92/100/104 は範囲外のため除外 0 名)、
BNCI 2014-001 被験者 1–9 で計算した。
