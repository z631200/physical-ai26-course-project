# Cup Stacking 專案交接指南

2026-12-15 更新（台北）｜目標是在這台 Ubuntu 電腦完成 `HCIS-CupStacking-SingleArm-v0`，讓 Franka 把藍杯疊到粉紅杯上。使用者希望以繁體中文逐步操作，親自觀察自動與手動示範。

**目前已完成錄製與抽樣回讀。下一個里程碑是讓 ACT 完成短訓練並跑通評估。** 尚無已驗證的 ACT checkpoint、rollout 成績或 A/B 結論。接手時先確認使用者當次需求，這份交接本身不會啟動訓練。

# 先確認工作位置

工作區為 `~/桌面/phyai_team`，下稱工作區。課程 Git repository 在其子目錄 `physical-ai26-course-project`。啟動腳本與預覽程式放在工作區，單獨 clone fork 不會取得這些工具或本機資料。

```bash
cd ~/桌面/phyai_team/physical-ai26-course-project
git status -sb
git remote -v
git log -1 --oneline
git merge-base --is-ancestor upstream/main HEAD && echo '已包含本機 upstream/main'
ls datasets/local
```

本次檢查時工作樹乾淨，`main` 與本機 `origin/main` 同為 `0a47d4e`，已包含本機 `upstream/main` 的 `60e3e6e`。未連線確認遠端最新版本。`origin` 指向個人 fork `z631200/physical-ai26-course-project`。官方 `HCIS-Lab/physical-ai26-course-project` 僅供取得更新，保留 `upstream` 的 push URL 為 `DISABLED`。保留使用者修改，未經要求不要推送、上傳資料或覆寫實驗。

# 現有資料與驗證範圍

資料位於 repo 的 `datasets/local/`，格式為 LeRobot v3.0，兩路 RGB 各 640 × 480、60 FPS。三份均已用 ACT 環境抽查首、中、末幀，影像與狀態、動作可讀。抽查只驗證資料可讀性，堆杯成敗仍須由正式評估判定。

| 資料夾 | 已存回合 | 幀數 | 交接備註 |
|---|---:|---:|---|
| `cup_auto_01` | 1 | 595 | seed 101，狀態機嘗試 3 次，保存 1 次。可作短訓練測試 |
| `cup_auto_02` | 1 | 595 | 與第一份的資料 Parquet SHA-256 相同，兩路 MP4 雜湊各自不同 |
| `cup_manual_01` | 1 | 2508 | 手動示範約 41.8 秒，建議回放檢查停頓和放杯結果 |

**兩份自動資料只計一條獨立軌跡。** 保留原檔，避免分到訓練與驗證兩邊。後續收集使用新 seed 和新名稱，分別記錄嘗試次數與保存次數。`cup_auto_01-preview.mp4` 是工作區的並排回放，訓練讀取完整資料集目錄。

# 本機環境與操作

硬體為 RTX 5070 Ti 16 GB，先前通過 NVIDIA 580.196.07 驗收。Python 3.11 的模擬與訓練環境分開使用。兩個啟動腳本會切換到 repo，建議各開一個終端機。

| 用途 | 從任意目錄執行 | 注意事項 |
|---|---|---|
| Isaac Sim 5.1、錄製及 rollout | `source ~/桌面/phyai_team/activate-sim.sh` | 使用 `.venv-sim`。原生 GUI 曾反覆無回應，優先使用背景模擬搭配獨立預覽 |
| ACT、資料檢查與 store | `source ~/桌面/phyai_team/activate-act.sh` | 使用 `.venv`、Torch 2.7.0+cu128。保留 `UV_NO_SYNC=1`，避免一般 `uv sync` 還原不相容的 CUDA 12.6 套件 |

在工作區執行下列指令可離線回讀。最後一行另啟視覺化工具，尚未確認該視窗能正常顯示。

```bash
cd ~/桌面/phyai_team
bash inspect-cups.sh cup_auto_01
bash inspect-cups.sh cup_manual_01 view
```

需要新增示範時選一條執行。腳本會自動載入模擬環境。省略 `--name` 可使用時間戳記，指定既有名稱會遭拒。自動模式的 `--count` 計嘗試次數，手動模式計保存回合數。

```bash
cd ~/桌面/phyai_team
bash record-cups.sh auto --count 3 --seed 202
bash record-cups.sh manual --count 1 --seed 203
```

點選手動預覽視窗並切換英文輸入。`B` 開始或繼續，`WASD` 平移，`J/K` 上升或下降，`M/C` 夾緊或張開。失焦會暫停。`R` 捨棄重來，待放杯穩定且顯示可儲存時按 `N`，`Esc` 捨棄未完成回合離開。等待 `FINALIZED`，再檢查保存數。

工作區的 `record-cups.py` 使用課程環境、狀態機與 LeRobot recorder。`cup-window.py` 是自製預覽，左側正面、右側手腕，支援整窗縮放。`watch-cups.sh` 僅供觀看。俯視、側視、單鏡頭放大、滾輪縮放及 F11 都還是提案。若擴充預覽，保留官方雙鏡頭資料格式並測量效能。

# 訓練與評估順序

1. 先讀 repo 的 `docs/cup_stacking_plan.md`、`docs/lerobot_training.md`、`docs/rollout.md` 與 `my_specs/object_pose.ttl`。原始作業在工作區的 `Course_Project_Robot_Learning_from_Evaluation_Feedback.pdf`。以下數字沿用 fork 實驗計畫，屬起始預算。

2. 使用 `cup_auto_01` 測試資料流程。依計畫先執行 `scripts/store.py ingest` 與 `verify`，核對實際 store 路徑，保留舊結果。單筆資料不足以證明位置覆蓋。短訓練預計 100 steps，再用 `eval/cup_stacking_eval.py` 原版評估 2 回合，保存 checkpoint、設定與 JSONL。

3. ACT 輸入為 `observation.images.front`、`observation.images.wrist` 和 9 維 `observation.state`。學習目標為 7 個絕對關節位置與 1 個夾爪指令。杯子座標與燈光供分析。正式 A/B 各規劃 50 次收集嘗試、5000 steps、50 回合評估。固定收集 seed 202、訓練 seed 123、評估 seed 42、batch 4、chunk 與執行步數各 100、單環境、逾時 20 秒。

4. A 先用預設位置。依 `store.py compare` 與失敗分布判斷 B 是否調整收集位置範圍。每杯起始區分為九格，每格至少兩筆為覆蓋門檻。分開保存資料、store 及 checkpoint，逐回合比對初始條件再比較成功率。空組列 N/A。

# 官方修正與交接紀錄

本機已確認 `single_arm_franka_cfg.py` 的 `use_joint_position_actions()` 呼叫 `set_franka_joint_damping(...)` 並設定 `num_rerenders_on_reset = 5`。手臂及夾爪阻尼統一為 10。`domain_randomization.py` 依 seed、全域 episode 編號及隨機化項目產生亂數。自訂控制程式避免逐步改寫 damping 或 stiffness。

依課程公告，舊版阻尼 4 的 rollout 須重跑。既有狀態機資料與模型可沿用，舊版鍵盤資料建議重錄或在報告揭露差異。錄製成功率與模型 rollout 成功率分開報告。

每次交接請更新日期、commit、變更檔案、資料集名稱、seed、嘗試與保存數、驗證結果、輸出路徑及下一個未完成步驟。先查本機現況，再沿用本文件的數字。
