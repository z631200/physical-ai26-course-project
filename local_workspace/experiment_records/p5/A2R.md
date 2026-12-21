# P5-A2 修訂版 R1｜PASS（E60）

2026-12-20 台北 01:27:49–01:40:21。本機 RTX 5070 Ti，驅動 580.196.07，DISPLAY=:1，Python 3.11.18。模擬用 .venv-sim，驗收用 .venv。由工作區根目錄執行，沿用 E59 的 seed 505、前十個起點、雙鏡頭及 eval 保存判定。獨立錄製一次，無補抽。**10/10 提起、堆杯成功、保存、與 V5 配對、正常通過 C2，0 次觸頂，最大 1,129 步。** 未執行 A3 或 ACT 訓練。

## 修正與重現

[原批 E59](A2.md) 第 4 集的回拉量已達 1 mm，手部極慢前移仍會反覆暫停。只對 `--sm p5a --p5a-tail-guard` 開啟修正。原 H=4 即將暫停時，在減速段且先前有暫停、手已達或越過目標、剩餘名義路程 ≤0.05 mm，並符合下列條件，才照原 S 曲線推進一個樣本。每步重新判定。

- 沿搬運方向手速介於 0（不含）至 0.02 mm/步，水平距離 <3 mm，三維單步位移 <0.3 mm。
- 回拉量曾達 1 mm 上限，當前仍 ≥0.95 mm 且足以涵蓋剩餘路程。初步離線判斷若只看低速、距離與回拉餘量，第 6 集也會變動，所以收窄至曾飽和且仍接近飽和的情況。
- 維持原有回授和指令限制。參考點自然到達後才依原 C2 連續三步決定換段。保留 400 步、1,200 步限制與 V5 夾爪等待。未開旗標仍走舊版。

[重放](A2R-replay.log)使用首批暫停請求及紀錄的位移重建時序，只用於檢查控制流程。[自測](A2R-selftest.log)和 [V7 回歸](A2R-regression.log)通過，136/136 比對相同。[原版檔案](pre-A2R/)對應 E58 的四個已修改檔，可用 A2R-original.sha256 核對原來 17 筆雜湊。

## 模擬與驗收

| 第 4 集 | 原批 | R1 |
|---|---:|---:|
| 防護暫停 | 199 步 | 152 步 |
| 搬運參考到達 | 未到達 | 第 359 步 |
| 搬運換段 | 第 400 步觸頂 | 第 361 步通過 C2 |
| 全程 | 1,152 步 | 1,113 步 |
| 手部越過峰值，控制器監測 | 0.9413 mm | 0.9356 mm |

第 4 集前 936 步的 IK 指令與前後狀態和原批相同，搬運第 346 步起共 14 步觸發，首次剩 0.03925 mm。第 359–361 步連續通過 C2。另 9 集全程指令和紀錄逐步相同。10 集搬運前保存的 8 維 action 和 9 維 state 逐幀與 V5 完全相同。

| 10 對中位數 | V5 | R1 | R1 較小 |
|---|---:|---:|---:|
| 手部沿搬運方向有號峰值 | 8.58 mm | 0.34 mm | 10/10 |
| 下降前兩杯水平距離 | 4.10 mm | 2.56 mm | 10/10 |
| 下降後、鬆爪前水平距離 | 1.62 mm | 1.27 mm | 6/10 |
| 全程步數 | 906.5 | 1,020 | 0/10 |

表格沿用 E59 的同精度比較。第 8、10 集下降前超過 3 mm。第 1、3、5 集合計 6 步回授更新不可行，與 E59 發生在完全相同的步號，控制器沿用上一個值。0 次 IK 指令越界，0 次超出原步長容差。修訂驗收程式曾將 V7 警告另列為阻擋項，核對 E59 與原規格後在執行驗收前移除此額外限制，逐集保留診斷。未放寬 A2 驗收條件。結束時有選用 DLSS 及 semaphore 清理警告，錄製退出 0 並完成 FINALIZED。

[驗收結果](trial_r1.json)與[日誌](A2R-check.log)均為 PASS。保存 10,194 幀，兩路 640×480、60 Hz。雙鏡頭各解碼完整 10,194 幀，抽查首中末 60 張通過，見[補充比對](A2R-audit.json)。[診斷](../../diagnostics/p5a_trial_r1.jsonl)及工作區 `p5a_trial_r1.log` 已保留。資料位於 `/tmp/phyai-p5a-r1.7AnPYGRv/lerobot/local/p5a_trial_r1`，系統可能清理 /tmp，兩批試錄均不得併入正式集。來源為 E59 診斷及 V5 原始資料。這 10 例用於開發，尚不能證明新起點或 ACT 成功率改善。

## 命令

本批實際錄製命令如下，僅供追溯。載入 activate-sim.sh 前設 ws 為工作區，trial 為 trial_r1_root.txt 中的新暫存目錄。不要重用舊輸出。

```bash
# HF_LEROBOT_HOME="$trial/lerobot" python -u "$ws/record-cups.py" auto --sm p5a --p5a-tail-guard --save-rule eval --cup-range eval --light-range eval --seed 505 --count 10 --name p5a_trial_r1 --views --diag "$ws/diagnostics/p5a_trial_r1.jsonl"
# physical-ai26-course-project/.venv/bin/python -I offline-checks/p5a_check.py trial_r1
```

可在工作區根目錄唯讀複核。最後一行列出 [A3 正式收集命令](../../P5_RUNBOOK.md)，不會啟動模擬。

```bash
sha256sum -c experiment_records/p5/A2R.sha256
sha256sum -c experiment_records/p5/A2R-original.sha256
sha256sum -c experiment_records/p5/A2R-dataset.sha256
physical-ai26-course-project/.venv/bin/python -I offline-checks/p5a_check.py selftest
physical-ai26-course-project/.venv/bin/python -I offline-checks/p5a_r1_check.py
physical-ai26-course-project/.venv/bin/python -I offline-checks/p5a_r1_audit.py
bash p5-agent.sh A3
```
