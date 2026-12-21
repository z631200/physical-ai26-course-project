# P6 本機正式評估｜V5 056170 與 T15 168510

本頁保留首兩組結果。最終選模及第三組配對見[三組正式評估](../eval-v150/README.md)，採用 V5-150 `168510`。

2026-12-21 台北 18:26–19:15，本機 RTX 5070 Ti（驅動 580.196.07），兩組並行。seed 20261230，各 50 回合，單環境、ACT h100（chunk 100）、TE 關、60 Hz、每回合上限 20 秒（1,200 步）。官方 `eval/cup_stacking_eval.py`（`5e9afa82…`）與 `scripts/rollout.py`（`0179bb5a…`）的 SHA-256 在執行前後一致，程式、成功條件與評估分布均未改動。兩組都使用原 50 集訓練的權重，store 為 `stores/cup_v5_eval`。

[統計](summary.json) · [逐回合](episodes.csv) · [截圖](figures/README.md) · [執行紀錄](../eval-formal-run.log)

## 結果

| 指標 | V5 056170 | T15 168510 |
|---|---:|---:|
| 官方成功（Wilson 95% 區間） | **25/50**，50%（36.6–63.4%） | **34/50**，68%（54.2–79.2%） |
| 覆蓋內／覆蓋外 | 25/50／0/0（N/A） | 34/50／0/0（N/A） |
| 提起 | 36/50 | 40/50 |
| 提起後成功 | 25/36 | 34/40 |
| 失敗分類 | 未提起 14、對準後失敗 10、提起後未對準 1 | 未提起 10、對準後失敗 6 |
| 原 50 集已見雙杯格對 | 12/22 | 14/22 |
| 原 50 集未見雙杯格對 | 13/28 | 20/28 |

**T15 對 V5（P6 探索比較，同資料、約三倍更新數）**

| 配對四格 | 次數 |
|---|---:|
| 兩者成功 | 19 |
| 僅 T15 成功 | 15 |
| 僅 V5 成功 | 6 |
| 兩者失敗 | 10 |

差值 +18 個百分點，雙側精確 McNemar p = 0.0784，未達 0.05，判讀為證據不足。提起配對 33／7／3／7（兩者／僅 T15／僅 V5／皆否），p = 0.344。兩者皆提起的 33 對中成功 19／8／4／2，p = 0.388。這是探索比較，不能取代 P6 主要比較（V5-150 對 V5）。

V5 的 25/50 高於先前五輪（18–24/50），同一權重在不同 seed 的成績有波動，各輪不可合併。

## 驗收

- 兩組 episode 0–49 完整，表頭 seed、任務、20 秒與 checkpoint 路徑皆符合。50 組雙杯起點、光照與任務指令兩組逐場相同且互不重複，與開發短測場景重疊 0 組。
- 兩組各從自己的 stdout 認領官方 JSONL，實體檔案不同：
  - V5 `physical-ai26-course-project/outputs/p6/eval/v5/official.jsonl`（原名 `20261221-182658.jsonl`，SHA-256 `8e0d22fed3d567b2bc0e098fe63a9a4ef188a477ad71cc7e12ba08fdef61adb5`）
  - T15 `physical-ai26-course-project/outputs/p6/eval/t15/official.jsonl`（原名 `20261221-182811.jsonl`，SHA-256 `bc99a6112dcbc9050ab151be4b836f63cf3a1c751274ed20c64d78ea9bfc6878`）
- 原始權重在執行後重新核對雜湊不變，工作副本只有 `config.json` 被官方程式改寫。結束碼皆 0，診斷 50/50 回合與官方結果一致。
- `store.py compare` 依序執行，兩組皆 50/50 在覆蓋內，無錯誤。圖與 findings 存在各組 `compare/`。
- 截圖 V5 512 張、T15 477 張，皆為 1280×480 front｜wrist 合圖，數量與每 100 步一張的規則相符。
- 並行期間顯存峰值 13,128 MiB（共 16,303 MiB），每 10 秒取樣見 `outputs/p6/eval/gpu_samples.csv`。

重算（唯讀，與現有檔案逐位元比對）：

```bash
source activate-act.sh && cd .. && python offline-checks/p6_eval_check.py formal --verify
```

## 執行前測試

| 測試 | seed | 回合 | 結果 |
|---|---:|---|---|
| 雙開短測 `outputs/p6/dev/` | 20261231 | 各 2 | V5 1/2、T15 1/2，驗收 PASS（[統計](../eval-dev/summary.json)）。V5 在 T15 開始步進前結束，未測到同時步進 |
| 重疊測試 `outputs/p6/dev-overlap/` | 20261232 | V5 6、T15 2 | 同時步進約 2.5 分鐘，顯存峰值 13.0 GB，兩檔分離、前兩場場景相同、畫面非黑 |

執行器為工作區 `run-p6-eval.sh`（`--stage dev|overlap|formal`），驗收為 `offline-checks/p6_eval_check.py`，截圖為 `offline-checks/p6_shots.py`。

## 限制

單一訓練 seed。T15 曾跨機續訓，資料載入順序重建。50 對的檢定力有限，未達門檻不代表兩者等效。全部回合皆在覆蓋內，無法比較覆蓋外成功率。
