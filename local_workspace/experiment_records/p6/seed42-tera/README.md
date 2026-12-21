# 跨組補充實驗：V5-150 與 tera0406 兩個模型（seed 42）

[V5-150 官方紀錄](official/v150.jsonl) · [widepos 官方紀錄](official/rollout_widepos.jsonl) · [widepos-aug 官方紀錄](official/rollout_widepos-aug.jsonl)

本實驗是跨組的探索性補充比較。**P6 的正式主結果仍是 seed 20261230 下 V5-150 的 45/50**（見 [../eval-v150/README.md](../eval-v150/README.md)）。這裡的數字不和該輪合併。

## 結果

| 模型 | 來源 | 官方成功 | 成功率 | Wilson 95% |
|---|---|---:|---:|---:|
| V5-150 168510 | 本機 RTX 5070 Ti，本次執行 | **39/50** | 78% | 64.8–87.2% |
| tera0406 act-cupstack-widepos | 隊友 Glows.ai 既有紀錄 | 47/50 | 94% | 83.8–97.9% |
| tera0406 act-cupstack-widepos-aug | 隊友 Glows.ai 既有紀錄 | 49/50 | 98% | 89.5–99.6% |

V5-150 的覆蓋分析以 stores/cup_v5_p6_150 計算，覆蓋內 39/50，覆蓋外 0/0（N/A）。隊友模型的 store 不在本機，所以沒有重算覆蓋。

### 場景核對

| 隊友模型 | 完全一致場數 | header 一致 |
|---|---:|---|
| widepos | **50/50** | 是 |
| widepos-aug | **50/50** | 是 |

- **逐場比較的欄位**：藍杯與粉杯的完整起點 (x, y, z)、rect_light 強度與色溫、任務指令。值取自 JSON 解析後的數值，不做四捨五入，以完全相等判定。
- **header 比較的欄位**：robot_base（位置、旋轉）、fixed_objects、task、官方評估檔雜湊、seed、num_envs、回合時限。
- 兩組都沒有差異，因此都做完整的配對檢定。

### 配對比較（皆為探索性，前者為 V5-150）

| 比較 | 兩者成功 | 僅 V5-150 成功 | 僅隊友成功 | 兩者失敗 | 成功率差 | 雙側精確 McNemar p | Bonferroni ×2（參考） |
|---|---:|---:|---:|---:|---:|---:|---:|
| V5-150 對 widepos | 38 | 1 | 9 | 2 | −16 pp | 0.0215 | 0.043 |
| V5-150 對 widepos-aug | 38 | 1 | 11 | 0 | −20 pp | 0.0063 | 0.013 |

- 主欄的 p 值**未經多重比較校正**。最右欄附上 Bonferroni 校正（×2）作為參考，兩項校正後仍低於 0.05。
- 只有 V5-150 成功的回合：對 widepos 是 ep 31，對 widepos-aug 是 ep 30。
- 只有隊友成功的回合：
  - 對 widepos：ep 10、13、19、24、29、32、33、37、44。
  - 對 widepos-aug：上述 9 個回合，再加 ep 27、42。
- 兩者都失敗的回合：對 widepos 是 ep 27、42。
- V5-150 失敗的 11 個回合：10、13、19、24、27、29、32、33、37、42、44。

### 解讀與限制

- 在 seed 42 的同一組 50 個場景上，兩個隊友模型的成功率都高於 V5-150，配對差距在統計上顯著。
- V5-150 在 seed 42 是 39/50，在 seed 20261230 是 45/50。同一份權重換 seed，成功數差了 6 場，與先前觀察到的 seed 間波動一致。
- 兩邊的訓練資料、資料量、更新數與增強方式都不同，所以這個比較只呈現整體差異，不能歸因到單一因素。
- 執行環境也不同。V5-150 在本機 RTX 5070 Ti 上執行，隊友在 Glows.ai 上執行，並使用無頭渲染。場景完全一致，但渲染與物理計算的細節可能有差異。
- 隊友的 rollout 輸出顯示 `chunk_size=100, n_action_steps=100`，與 TE 關閉相容（TE 要求 horizon 為 1）。不過我無法取得他們的權重或 config.json 來直接核對，`act-cupstack-widepos-aug` 的 stdout 在附件中也不完整。成功數改以逐場 status 重算，並與歷史成績 47/50、49/50 交叉核對，兩者相符。

## 資料來源與雜湊

- **V5-150**：
  - 權重：`glows-results/p6/.../cup_v5_p6_150/checkpoints/168510/pretrained_model`。7 個檔案都與 `glows-results/p6/cup_v5_p6_150-candidate.sha256` 一致，model.safetensors 的 SHA-256 為 `ff73105a…08cfa`。
  - 設定：config 為 chunk 100、n_action_steps 100、TE null。評估後原始權重沒變，工作副本只有 config.json 被官方程式改寫。
  - 官方 log：`physical-ai26-course-project/outputs/p6/seed42-tera/v150/official.jsonl`，原名 `outputs/rollout/20261221-214613.jsonl`，SHA-256 `d5c0bc6366e209313aa5f363bcb4859df880eaf0d581de823b5c96951979b82f`。header 的 checkpoint、seed 42、num_envs 1、20 s 都正確，episode 0–49 完整，exit code 0。
  - 評估程式：`eval/cup_stacking_eval.py` 的 SHA-256 為 `5e9afa82…f6b83cf`，與官方相同。
  - 實際命令與 P6 正式輪相同，只改 seed 和輸出路徑（全文見 `v150/command.txt`）：
    ```
    python -u ../rollout-p5w.py --diag-out .../outputs/p6/seed42-tera/v150/diag.jsonl --task=eval/cup_stacking_eval.py --policy_type=lerobot-act --policy_checkpoint_path=.../outputs/p6/seed42-tera/v150/pretrained_model --device=cuda --enable_cameras --eval_rounds=50 --seed=42 --num_envs=1 --policy_action_horizon=100 --episode_length_s=20
    ```
  - 同目錄另保存 stdout（`rollout.log`）、`diag.jsonl`、449 張影格（`shots/`）、`compare/` 和 `gpu_samples.csv`（顯存峰值約 7.5 GB）。
- **tera0406**：兩份檔案從附件 `/home/cheng/.codex/attachments/84fa6c08-…/貼上的文字.txt` 依 diff 檔案邊界原樣擷取，去掉行首的 `+`，存於 `physical-ai26-course-project/outputs/p6/seed42-tera/tera0406/`。兩份的 header 都核對過：官方評估檔雜湊相同、seed 42、num_envs 1、20 s，episode 0–49 完整。

  | 檔案 | 擷取行號 | git blob | SHA-256 | checkpoint |
  |---|---|---|---|---|
  | rollout_widepos.jsonl | 2893–2943 | `3489adf`，與 diff 的 index 行一致 | `9561c9e0…f6926bf` | act-cupstack-widepos/checkpoints/last |
  | rollout_widepos-aug.jsonl | 2575–2625 | `d75b6ab`，與 diff 的 index 行一致 | `f0c953e8…fdf618d` | act-cupstack-widepos-aug/checkpoints/last |

## 檔案與重算

- `summary.json`：三組成績、來源與雜湊、場景核對（含 header 的雙方原值）、配對比較。
- `episodes.csv`：每回合 1 列。欄位包括：
  - 三個模型各自的結果；
  - 與兩個隊友模型的場景是否吻合；
  - 每組比較的配對類別（both／only V5-150／only teammate／neither）；
  - 雙杯起點、燈光強度、色溫和任務指令。
- `run.log`：本次執行的紀錄。
- 重算方式：
  - `bash run-p6-eval.sh --stage seed42-tera`：重跑 V5-150。此 stage 固定使用 seed 42 與獨立輸出目錄，並刻意跳過 seed 查重。
  - `physical-ai26-course-project/.venv/bin/python offline-checks/p6_seed42_tera.py [--verify]`：重算統計。`--verify` 會逐位元比對既有輸出，目前已通過。
