# P6｜V5 示範擴量完成

2026-12-21。原版 V5 在 seed 1010 的 100 次嘗試全數成功，新增 90,323 幀。合併原 seed 505 的 50 集、44,935 幀後，共 **150 集、135,258 幀、60 Hz**。資料集位於 `physical-ai26-course-project/datasets/local/cup_v5_p6_150`。

- [來源清單](sources.json)記錄每集的來源、seed、嘗試號及新集號。原始資料與控制器的[雜湊](inputs.sha256)在錄製後重新核對通過。合併版另有[雜湊](merged.sha256)。
- [合併驗證](merge-verification.json)通過。逐幀動作與狀態一致，雙相機 300 段壓縮畫面資料一致，抽查每集首、中、末合計 900 張解碼畫面，像素皆相同。
- [課程杯位驗證](verify.log)通過。藍杯、粉杯各 9/9 格，每格至少 2 集。146 集兩杯皆在界內，4 集有邊界警告，原始組 2 集與新增組 2 集。界外杯位未計入相應格子的覆蓋。
- 雙杯格對從 34/81 增為 64/81，新增 30 種，其中合併後有 44 種格對至少出現兩次。[藍杯覆蓋圖](object_pose__blue_cup.png) · [粉杯覆蓋圖](object_pose__pink_cup.png)

錄製日誌為 `record-seed1010.log`，逐次診斷為工作區 `diagnostics/cup_v5_p6_add100.jsonl`。資料階段已完成。後續預定訓練步數為 169,075，並另存 168,510 步作等更新數對照。[P6 實驗計畫](../../P6_PLAN.md)

## Glows.ai 訓練與正式候選

2026-12-21。RTX 6000 Ada 上的 7 步短訓通過，第 3、6、7 步權重均可載入。正式 ACT 從頭訓練 169,075 步，歷時約 1 小時 50 分。遠端驗證通過 56,170、112,340、168,510、169,075 四份 checkpoint。正式候選為 **168,510 步**。

本機已下載候選的 7 個推論檔與訓練日誌，共 8 項 SHA-256 核對通過。訓練設定符合 seed 123、batch 4、h100、TE 關閉，日誌共 338 筆有限 loss，最後一筆為 0.027。

本機候選位於 `glows-results/p6/physical-ai26-course-project/outputs/train/cup_v5_p6_150/checkpoints/168510/pretrained_model`，來源清單為同一備份根目錄的 `cup_v5_p6_150-candidate.sha256`。V5 與 T15 的正式紀錄已驗收，接續評估 V5-150 後以相同的 50 個場景配對。[本機 V5 與 T15 結果](eval/README.md)
