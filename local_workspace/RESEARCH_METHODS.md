# 堆杯研究方法與取捨｜2026-12-21

**[P6 正式結果](./experiment_records/p6/eval-v150/README.md)｜2026-12-21 完成。個人模型採用 V5-150 `168510`。** 同一批 50 個場景（seed 20261230），V5 25/50、T15 34/50、V5-150 **45/50（90%）**。主要比較比 V5 高 40 個百分點，雙側精確 McNemar p = 0.000036，通過預設替換門檻。

沿用 V5 狀態機，原 50 集加上新增 100 集，共 135,258 幀。訓練至 169,075 步，依[事前計畫](./P6_EVAL_PLAN.md)只評估第 168,510 步的 V5-150。同更新數下比 T15 高 22 個百分點（探索性 p = 0.027）。主要比較同時增加示範與更新次數，無法單獨估計資料量的效果。

主要比較中僅 V5-150 成功 22 場，僅 V5 成功 2 場。T15 對 V5 高 18 個百分點（探索性 p = 0.078），證據不足。每組只有一個訓練 seed，T15 曾跨機續訓。

## 歷史紀錄（以下決策與待辦僅適用於當時輪次）

> **[C7 閉環交叉推論完成](experiment_records/p5/c7/README.md)，保留 V5 056170。** 20 對開發場景 V5／C1 提起 17／13、成功 11／13，與 C5 分列。同輸入換模型未見一致水平偏差。僅 V5 提起的場景中，C1 合爪附近杯位移中位約 32 mm，C5、C7 都觀察到。下一步優先離線追溯首次推杯時間，暫不改合爪或重訓。以下為歷史紀錄。

> **[C6 抓取診斷完成](experiment_records/p5/c6/README.md)，保留 V5 056170。** C5 提起 V5 35/50、C1 25/50。僅 V5 提起的 14 對中，C1 在合爪前 30 步全部離杯心更遠。C1 較早到達相同高度，沒有一致提前合爪的證據。若續做，先交叉回放第 200、300 步附近的閉環輸入。未重訓。以下為歷史紀錄。

> **[E71 C3 正式資料驗收通過](experiment_records/p5/c3/README.md)。** V5 原 40 集與正式回正 10 集共 45,400 幀，雙杯各 9/9 格，兩筆越界警告。C4 封包已在本機核對，尚未上傳或訓練。保留 V5 056170。

> **[E70 C2 離線驗收通過與 C3 命令](experiment_records/p5/c2/README.md)。** 40 集 V5 加 10 集試錄共 45,400 幀，僅供演練。此為歷史演練，正式集另見 E71。保留 V5 056170。

> **[E69 改良版 C1 試錄通過](p5c/C1.md)。** +25、+40 mm 各 5 集，10/10 回正且堆疊成功。下降前水平距離中位數 C1 7.78 mm、V5 3.65 mm。保留 V5 056170，未正式收集、訓練或評估 C1。下列舊輪次記錄各階段當時的決策。

> **[P5-T 續訓與正式評估完成（E66–E68）](experiment_records/p5/continuation/RESULTS.md)，保留 V5 056170。** T10 與 T15 開發輪同分，依規則選 T10。正式 50 對，V5 24/50、T10 26/50，差 +4 個百分點，雙側精確 McNemar p = 0.804，未達替換門檻。E68 後優先進行 C1 回正試錄。

> **[P5-W 訓練與正式評估完成（E64–E65）](experiment_records/p5/weighted/RESULTS.md)，保留 V5 056170。** 新 seed 20261224，50 組完全配對。官方成功 V5 18/50、Hybrid 14/50、加權 Hybrid 12/50。加權對原版差 −4 個百分點，雙側精確 McNemar p = 0.804。結束加權支線。B1、C1 未啟動。

[現行研究規劃](CUP_STACKING_PROPOSAL.md) · [作業核對](report/REQUIREMENTS.md) · [HF 逐版比較](experiment_records/hf_20261220/README.md) · [P5 執行手冊](P5_RUNBOOK.md)

| 優先序 | 可驗證假設 | 能改變決策的結果 |
|---|---|---|
| P5-T | 固定資料，延長訓練能否提高成功率 | 開發輪四版各 20 集選 T10。正式 50 對中多成功 2 集，改善證據不足。兩輪分開統計。 |
| P5-W | 調整搬運起點比例能否改善接近與提起 | E65 固定資料與更新，h200 水平距離中位數 20.47→13.17 mm，提起 21→24，成功 14→12。單一訓練種子及抽樣順序改變限制因果解釋。 |
| P5-A | 保留抓取，改善搬運末端，減少下降前失準 | E60 支持示範可行性。A5 以全體官方成功比較，另列提起、失準和逾時。 |
| B1 有條件 | 新起點可改善未見格對 | 公開版本可能重複舊動作。若 A5 也見格對差距，比較相同生成規則的 50 與 100 集，列實際新增組合、重複率及遍數。 |
| C1 資料完成 | 已對準後偏離，缺少可模仿的修正 | 試錄 +25、+40 mm 各 5 集，沿原方向越過後退回。這是預定軌跡，未使用 DART。已等量替換 10/50 集，後續須檢查提起、再失準及總成功。 |
| 暫緩 | 縮短示範、移除 state、影像增強或改推論 | 19/25 個公開版本中位 595 幀，速度和成功率關係未明。若 A5 逾時增加再單測節奏，勿與換段或擴量混做。 |

### 歷史研究筆記

以下保留 2026-12-16 的假設、文獻與當時實作狀態。現況以表列決策及 E57–E60 為準。

> 早期修訂，當時的執行順序以 [PROJECT_HANDOFF.md](PROJECT_HANDOFF.md) 第 2–4 節為準。本文保留各方法的原始構想與論文。使用者修正了下列兩點，已改入本文並在本機原始碼核對：
> 1. **移除 state**：ACT 可以不接收關節嵌入，但 `modeling_act.py` 第 431、455 行建立遮罩和零潛在向量時仍讀取 `batch[OBS_STATE].device`。因此資料集和 batch 必須保留 `observation.state`，只從策略的 input_features 拿掉。
> 2. **DART 標籤**：官方 IK 每步依目前關節狀態計算（見交接第 638 行），所以正確標籤必須由狀態機依**受擾後的觀察**重新計算，不能直接沿用未擾動軌跡的關節目標。V6 把刻意偏移也錄成示範動作，不算完整的 DART。
> 3. **順序**：交接改為先做 V7（水平到點停穩）。state-free 作為不必重錄的獨立對照；DART 只在 V7 仍無法回正時另設小擾動組。

## 1. 要解決的問題

| 現象（V3、V5 各執行方式共 12 次夾起） | 出處 |
|---|---|
| 夾起後沿搬運方向越過粉紅杯 66–138 mm 而且不下降；成功的兩回合只越過 14–16 mm | 交接「失敗方向實測」 |
| 偏離角相對搬運方向全為負（−2° 到 −54°），世界座標約在 +X ±35° 內 | 同上 |
| h20 夾取時會卡住；h50、TE 不會，但搬運越過在所有方式都出現 | 交接「跨四種執行方式的結論」 |
| 第 3 集起點永遠夾不到，第 1 集常在半空閉合 | 同上 |
| V5 示範本身搬運也會走過頭（中位數 7.4 mm），參考點停下時手還落後 11–24 mm | 交接 V7 規劃 |

使用者已要求 V7「不可發生橫向走過頭」，規劃中（梯形速度、回正只從未到的一側開始），尚未實作。

## 2. Entry level 允許的範圍

作業 PDF §2.1：entry level 可以改**訓練資料**（收集方法、環境設定、資料量）與**策略設計與部署**（架構、訓練設定、rollout 參數）。§5.7 rollout contract 寫明「可自訂輸入與輸出特徵，只要和 rollout contract 一致」。

- 預設輸入：`observation.state`（9 維關節）、`observation.images.front`、`observation.images.wrist`、`task`。
- 輸出：`action`（8 維；7 個絕對關節目標加 1 個夾爪指令，<0 閉合）。
- `scripts/rollout.py` 支援 `lerobot-diffusion / act / groot / smolvla / xvla / pi0 / pi05`。

下列方法都不改任務、場景、成功判定或評估檔，因此都在 entry level 內。

## 3. 方法總覽

| # | 方法 | 對應問題 | 改哪裡 | 成本 | 建議 |
|---|---|---|---|---|---|
| A | DART：示範時注入雜訊、標籤保持乾淨 | 越過後不會回正 | 錄製器、狀態機 | 改程式＋重錄＋訓練 | **優先** |
| B | 拿掉 `observation.state`（state-free） | 該停時停不下來（copycat 捷徑） | 訓練設定 | 只需重訓 | **優先，最便宜** |
| C | Diffusion Policy 對照 | 架構比較 | 訓練設定 | 重訓（較慢） | **優先** |
| D | AWE 路徑點抽取 | 示範簡化、縮短決策長度 | 資料前處理 | 中 | 次要 |
| E | 動作一致性指標（Belkhale） | 量化示範品質、報告論證 | 離線分析 | 低 | 次要，報告用 |
| F | 影像增強 | 燈光（V-AUG）泛化 | 訓練設定 | 低 | 次要 |
| — | BID 推論時取樣 | 動作分塊反應性 | rollout 推論 | 高 | 不建議 |

## 4. 各方法細節

### A. DART：雜訊注入（Laskey et al., CoRL 2017）

- 論文：<https://proceedings.mlr.press/v78/laskey17a.html>，arXiv 1703.09327。
- **做法**：錄製時對「實際執行的動作」加雜訊，讓手臂進入稍偏的狀態；資料集裡存的仍是示範者（狀態機）的**正確動作**。策略因此看過偏掉的畫面，也學到從那裡往目標修正。雜訊大小調成接近訓練後策略的誤差。
- **論文結果**：Toyota HSR 雜物中夾取，比 Behavior Cloning 平均高 62%；MuJoCo 上接近 DAgger，但不需人工逐步修正。
- **和本專案的關係**：
  - V6 的回正示範是同一個想法的「刻意偏移」版本，DART 可作為報告的文獻依據。
  - 使用者審 V6 時擔心「刻意越過可能讓模型學成繼續前進」。DART 的關鍵差異是**偏移的動作不寫進標籤**；V6 目前存的是實際執行的越過動作。
  - 和 V7「只從未到的一側回正」相容：雜訊可限制在沿移動方向分量 ≤ 0。
- **實作要點（待驗證）**：
  - V5/V6 的參考點沿直線前進、與手的狀態無關。可以在 IK 前對參考點加小雜訊（例如 xy 方向數 mm，時間上平滑）。標籤由狀態機依受擾後的實際關節與手部狀態，朝未擾動參考點重新計算 IK 得出（修訂：原寫「未加雜訊參考點對應的關節目標」不正確，因為 IK 是依目前狀態做增量計算）。
  - 擾動只考慮「未到目標一側」或側向偏差，並持續量測實際越過量。
  - **待確認**：`record-cups.py` 第 254 行 `env.step(action)` 送的動作就是錄進資料集的動作。要做「執行 ≠ 記錄」，必須改錄製流程或在錄後替換 action 欄位。需先查 LeIsaac recorder 從哪裡取 action。
  - 雜訊大小可用現有 rollout 診斷（越過量、夾取水平差）估計。
- **實驗**：相同起點、示範數、訓練步數，只比「無雜訊」與「DART」。

### B. 拿掉本體感測狀態（state-free）

- 論文：Do You Need Proprioceptive States in Visuomotor Policies?（2025）<https://arxiv.org/abs/2509.18644>，專案頁 <https://statefreepolicy.github.io>。
- 相關：copycat / inertia 問題 <https://arxiv.org/abs/2207.09705>。
- **論點**：關節狀態會成為捷徑。策略可能靠關節角記住「這段軌跡還在往前走」，沒有看畫面判斷杯子是否到位。症狀是在該切換行為的時刻停不下來，和搬運越過、不下降很像。
- **論文結果**：拿掉 state 後，高度泛化成功率由 0% 升到 85%，水平泛化由 6% 升到 64%。
- **重要限制**：論文用的是**相對末端位移動作**，並確保鏡頭看得到所有任務物件。本作業動作是**絕對關節角**，沒有 state 時策略只能從影像推算手臂位置，效果不一定能照搬。報告必須寫明這點。
- **可行性**：本機 LeRobot `modeling_act.py` 以 `if self.config.robot_state_feature:` 包住 state 嵌入（第 301、315、340、410、462 行），但第 431、455 行仍讀 `batch[OBS_STATE].device`（修訂）。因此保留資料集與官方輸入，只從策略 input_features 移除。實作前要確認訓練、儲存、重新載入與推論都能運作，並固定影像、改變關節數值，檢查模型確實不使用 state。若只是把關節歸零，應明列為遮蔽實驗。
- **待確認**：`lerobot-train` 怎麼從 input_features 移除 `observation.state`（命令列覆寫或另建只含影像的資料集副本）。
- **實驗**：同一份資料、同訓練設定，只比有無 state。完全不用重錄，是最便宜的消融。

### C. Diffusion Policy 對照（Chi et al., RSS 2023）

- 課程 rollout 範例本身就用 `lerobot-diffusion`，作業 PDF §3.4 列為推薦起點。
- **理由**：可建模多峰動作分布，搭配較短的執行步數（receding horizon）重新規劃，可能比 ACT 長 chunk 更早修正越過。
- **注意**：訓練與推論比 ACT 慢；影像 480×640，crop/resize 設定要先查本機版本的預設值。
- **實驗**：同一份資料，固定 seed，和 ACT h100/h50/TE 比較夾起數、越過量、官方成功數。

### D. AWE：自動路徑點抽取（Shi et al., CoRL 2023）

- 論文 <https://arxiv.org/abs/2307.14326>，套件 `robot-awe`。
- **做法**：只用本體資料，把示範壓成線性插值後誤差在門檻內的最少路徑點，以路徑點當標籤訓練。搭配 ACT 在模擬最多提升 25%、真機 4–28%，決策長度最多縮短 10 倍。
- **注意**：作者指出路徑點會增加條件動作分布的多峰性，表達力不足的策略可能變差。V5/V6 已是直線分段，路徑點本來就少，增益可能有限；但可用來論證「簡化軌跡、去掉靜止幀」的方向。
- 官方實作是原始 ACT repo（`--use_waypoint`），移植到 LeRobot 需另外工作。

### E. 示範品質指標（Belkhale et al., NeurIPS 2023）

- 論文 <https://arxiv.org/abs/2306.02437>，即作業 PDF 引用的 [19]。
- **論點**：動作一致性比單純增加狀態多樣性更重要；狀態多樣性不一定和成功率相關。
- **用途**：
  - 解釋為什麼 V5 改等速、V6 改由狀態觸發換段（減少同一狀態下動作不一致，如固定停頓造成的靜止幀）。
  - 離線指標：相近狀態（本體或末端位置）的動作變異。可在 V5、V6、V7 資料間比較，不需模擬器。
- 後續應用：How to Train Your Robots? <https://arxiv.org/abs/2503.07017>。

### F. 影像增強（LeRobot 內建）

- 官方文件 <https://huggingface.co/docs/lerobot/lerobot-dataset-v3>；`lerobot-train --dataset.image_transforms.enable=true`，預設關閉，只在訓練時作用。
- ACT 沒有其他內建影像增強，這是唯一選項。可先用 `lerobot-imgtransform-viz` 預覽，避免增強過強。
- 主要幫助燈光（V-AUG）軸泛化，對搬運越過幫助不大；可放進最終模型，不必單獨做實驗。

### 不建議：BID（Liu et al., ICLR 2025）

- <https://arxiv.org/abs/2408.17355>。推論時每步取樣多個候選，依前後一致性挑選。需要隨機性策略，要改 rollout 推論流程，計算量大，超出 entry level 合理範圍。

## 5. 建議順序（原始版本，已由交接文件取代）

1. **B：拿掉 state**。用現有 V5 正式資料重訓一次，和 V5 h100 比較。不需重錄。
2. **A：DART 乾淨標籤**。併入 V7 錄製設計（梯形速度、回正只從未到的一側），先用暫存 3 回合確認，再正式錄製。
3. **C：Diffusion**。用最終資料集和 ACT 對照。
4. E 的指標和 F 的增強可隨時加入，主要支援報告。

每個比較只改一個變因；5 回合只作篩選，結論以 50 回合、固定評估 seed 42 為準。

## 6. 待討論問題

1. DART 的「執行 ≠ 記錄」要改錄製器，還是錄後替換 action 欄位？哪個比較不會破壞官方 recorder 的資料格式？
2. 雜訊大小怎麼定：依 rollout 實測誤差（越過 66–138 mm 太大），還是依 V5 示範本身的追蹤誤差（數 mm 到 2 cm）？
3. state-free 在絕對關節動作下是否可行？要不要同時試「保留夾爪寬度、拿掉手臂關節」的折衷版本？
4. 第 3 集起點夾不到、第 1 集半空閉合屬於夾取問題，上述方法多針對搬運。是否需要另外處理（例如夾取段也加 DART 雜訊）？
5. 只能訓練少數幾次時，B 和 A 哪個先做？

## 7. 參考來源

- DART：<https://proceedings.mlr.press/v78/laskey17a.html>
- State-free Policy：<https://arxiv.org/abs/2509.18644>、<https://statefreepolicy.github.io>
- Copycat 問題：<https://arxiv.org/abs/2207.09705>
- AWE：<https://arxiv.org/abs/2307.14326>
- Data Quality in Imitation Learning：<https://arxiv.org/abs/2306.02437>
- How to Train Your Robots?：<https://arxiv.org/abs/2503.07017>
- LeRobot 資料集與影像增強：<https://huggingface.co/docs/lerobot/lerobot-dataset-v3>
- BID：<https://arxiv.org/abs/2408.17355>
- 社群經驗（未正式引用）：ACT 靜止幀 <https://amarrmb.github.io/robotics-glossary/guides/act-training-lessons>、Policy Idling <https://arxiv.org/html/2508.15669v1>

## 8. 交接第 4 節新增文獻的核對（2026-12-16）

| 交接中的標示 | 核對結果 |
|---|---|
| ISR 軌跡標準化 arXiv 2606.22907 | 存在。標題 *Improving Robotic Imitation Learning via Trajectory Standardization*（Yang et al., 2026）。內容是依資訊量重新取樣，移除小動作與停頓冗餘，與交接描述一致。 |
| 分階段分析 ACT arXiv 2609.05376 | 存在。標題 *What Matters, When? Diagnosing and Improving Conditional Visual Grounding in Visuomotor Imitation Policies*（Chavan et al., ECCV 2026 workshop 延伸摘要）。主題是干擾物下的視覺定位，分階段（夾取、放置）只是其中一部分。拿來支持「分階段條件成功率」可以，但標示宜改為「分階段視覺定位診斷」。 |
| DASH-ACT, Sensors 26(22) 7239 | 存在。*Demonstration-Adaptive Step-Horizon Action Chunking for Manipulation*（Cao et al., 2026）。論文自承多重比較校正後增益不顯著。交接「調整固定 h 不等於重現論文」正確。 |
| S 型加減速與輸入整形 SAGE 10.1177/17298806261431130 | **無法核對**。出版社網站拒絕自動讀取（403）。需由人在瀏覽器確認標題與內容。 |
| DemoGen（openreview Idgq0kJdSn） | 該連結只回傳瀏覽器驗證頁，無法核對。論文本身確實存在：arXiv 2502.16932（Xue et al., RSS 2025），建議改用 <https://arxiv.org/abs/2502.16932>。 |
