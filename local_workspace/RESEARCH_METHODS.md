# Cup Stacking 可用研究方法（供 agent 討論）

2026-12-16｜接續 [專案交接](PROJECT_HANDOFF.md) 與 [搬運與放置改善提案](CUP_STACKING_PROPOSAL.md)。**本文件只整理文獻與可行做法，尚未實作或執行任何實驗。** 啟動模擬、評估、長時間運算或正式錄製前，仍須先向使用者說明並取得同意。

> **2026-12-16 修訂：現行執行順序以 [PROJECT_HANDOFF.md](PROJECT_HANDOFF.md) 第 2–4 節為準。** 本文保留各方法的原始構想與論文。使用者修正了下列兩點，已改入本文並在本機原始碼核對：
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
