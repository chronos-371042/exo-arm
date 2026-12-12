# 公開データセット

データは `datasets/` 以下に取得され、リポジトリには含めない。全て `SignalOrigin.RECORDED` として扱う。

## PhysioNet EEG Motor Movement/Imagery (EEGMMIDB)

* 取得: `exoarm dataset fetch physionet --subjects 1-50` (MNE の `eegbci.load_data` 経由で physionet.org から)。
* 出典: Schalk et al., *BCI2000*, IEEE TBME 2004; Goldberger et al., *PhysioNet*, Circulation 2000。
  ライセンスは PhysioNet 上の記載 (Open Data Commons Attribution) に従うこと。
* 使用ラン: 4, 8, 12 (左右手の **運動想起**)。160 Hz、64ch のうち運動野周辺 21ch を EEG、
  Fp1/Fp2 を眼電位参照 (EOG 型) として使用 (EEGMMIDB には EOG 電極がないため)。
* ラベル: T0 → rest, T1 → left_hand, T2 → right_hand。1 ラン約 2 分、各試行約 4.1 s。
* 除外: 被験者 88, 92, 100, 104 (サンプリング周波数 / アノテーション不整合が文献で報告)。
  評価に使った 1–50 にはこれらが含まれないため、除外は 0 名。
* 評価分割:
  * `cv5_*`: 3 ランを結合し、**試行 ID でグループ化した** 層化 5 分割 (同一試行の窓が学習と検証に跨らない)。
  * `holdout_*`: R04+R08 で学習、R12 で検証 (ラン間 = 同一日内の時間的汎化)。
  * オンライン再生: R04+R08 で学習したプロファイルで、R12 を実時間と同じ順序・チャンクで
    オンラインデコーダと安全ゲートに通す (`evaluation/online_replay.py`)。

## BNCI 2014-001 (BCI Competition IV 2a)

* 取得: `exoarm dataset fetch bnci2a --subjects 1-9` (`bnci-horizon-2020.eu` の .mat を直接取得)。
* 出典: Tangermann et al., *Review of the BCI Competition IV*, Front. Neurosci. 2012。
  ライセンスは配布元の記載 (CC BY-ND 4.0) に従うこと。
* 22ch EEG + 3ch EOG, 250 Hz。4 クラス (左手・右手・両足・舌)、セッション T (学習日) と E (評価日、別日)。
* 各試行: 0 s 固視十字、2 s 手がかり提示、2–6 s 運動想起。
  * 運動想起エポック: 手がかり +0.5 s から 2 s 窓。
  * **rest エポック: 固視期間 [0, 2) s**。窓が手がかりに重ならないよう、イベント開始を 0.5 s 前にずらして
    標準の tmin=0.5 s と整合させている (この修正前は rest 窓が 1 つも切り出されず、3 クラス課題が
    黙って 2 クラスになっていた — エポック化は現在、イベントはあるのに窓が取れないクラスがあると例外を出す)。
  * EOG 専用ラン (試行なし) はスキップ。専門家による artefact 試行マークは保持するが除外しない。
* 評価分割:
  * `cv5_T_2class`: セッション T 内、試行グループ 5 分割。
  * `TE_*`: T で学習 → E で検証 (**別日 = セッション間汎化**)。
  * `session_adaptation_3class`: T で学習、E の最初の 2 ランの rest 窓 (ラベルは使わず「安静指示中」
    という条件のみ利用) で再中心化、E の残り 4 ランで検証。適応データと検証データは重ならない。
  * `recentered_ts_lr`: E 全体の平均で再中心化する transductive な参考値 (オンラインでは実現不可)。

## 前処理 (全データ共通)

1. 因果ハイパスフィルタ 1 Hz + 50/60 Hz ノッチ (SOS, 状態付き) — オンライン経路と同一。
2. エポックは 1 s の前置パディング付きで切り出し、パイプライン内の因果バンドパス (8–30 Hz) の
   過渡応答がパディング側に落ちるようにする (オンライン時のリングバッファと同条件)。
3. EOG 回帰 (学習データで係数推定) → 不良チャネル除外 (学習 fold 内でラベルを使わずに判定) →
   共分散 / CSP 特徴。

ゼロ位相 (`filtfilt`) フィルタは可視化・オフライン解析用に `filter.design.offline_filter` として
存在するが、評価・オンライン経路では使っていない。
