# Cup Stacking 本機工作區快照

**跨組補充實驗（seed 42）**。V5-150 第 168,510 步成功 39/50（78%），tera0406 的 widepos 為 47/50（94%），widepos-aug 為 49/50（98%）。兩組各 50/50 場的杯位、燈光及指令逐場一致。以 V5-150 減對手計算，差值依序為 −16、−20 個百分點，雙側精確 McNemar p 為 0.0215、0.0063，兩項 Bonferroni 校正後為 0.0430、0.0127。此為單一 seed 的跨機探索比較。P6 正式選模依 seed 20261230 的 V5-150 45/50 對 V5 25/50，採用 V5-150。 [補充實驗紀錄](experiment_records/p6/seed42-tera/README.md)

**[P6 正式結果](./experiment_records/p6/eval-v150/README.md)｜2026-12-21 完成。個人模型採用 V5-150 `168510`。** 同一批 50 個場景（seed 20261230），V5 25/50、T15 34/50、V5-150 **45/50（90%）**。主要比較比 V5 高 40 個百分點，雙側精確 McNemar p = 0.000036，通過預設替換門檻。

沿用 V5 狀態機，原 50 集加上新增 100 集，共 135,258 幀。訓練至 169,075 步，依[事前計畫](./P6_EVAL_PLAN.md)只評估第 168,510 步的 V5-150。同更新數下比 T15 高 22 個百分點（探索性 p = 0.027）。主要比較同時增加示範與更新次數，無法單獨估計資料量的效果。

[交接](PROJECT_HANDOFF.md) · [英文報告](report/report_draft.md) · [個人成果包](report/contribution/README.md) · [交付清單](report/REQUIREMENTS.md)

**公開資源（2026-12-22）**　資料集 [`edu631200/cup_v5_p6_150`](https://huggingface.co/datasets/edu631200/cup_v5_p6_150) revision `647d6b9d9b7ddd69b2efff692d7b504a0502a9d4`；V5-150 權重 [`edu631200/act_cup_v5_p6_150`](https://huggingface.co/edu631200/act_cup_v5_p6_150) revision `efb6f0cda083ca2a2715396dad7b0e49781dd83a`；團隊分支 [`b_M144020014`](https://github.com/MegaChenTW/PHYAI-final/tree/b_M144020014/M144020014)。

原始腳本預期與 `physical-ai26-course-project/` 並列，請從上一層啟動。

還原後從工作區根目錄執行 `sha256sum -c experiment_records/p5/A2R.sha256` 複核 [A2 修訂版](experiment_records/p5/A2R.md)。暫存資料集不在快照內。自測需要本機資料集 `cup_v5_eval` 與 `cup_v78_c2_act_b505` 及對應診斷。詳見 [P5 派工手冊](P5_RUNBOOK.md)。

[P5-T 續訓](experiment_records/p5/continuation/README.md) 已完成。重算需原工作區的 glows-results/p5t、outputs/p5/t-dev、outputs/p5/t-formal、原始權重與 V5 store。快照保留 glows-p5t 腳本與清單，封裝檔與模型只在原工作區。

C3 大型資料及 glows-p5c/p5c.tar 只在原工作區。快照包含錄製診斷、驗收紀錄、封裝腳本及雜湊。

## 內容

| 位置 | 內容 | 還原到 |
|---|---|---|
| `*.py`、`*.sh`、`act-cu128.txt` | 錄製、狀態機（V2–V7、P5-A）、診斷、環境工具 | 工作區根目錄 |
| `PROJECT_HANDOFF.md`、`LOCAL_EVAL_HANDOFF.md`、`RESEARCH_METHODS.md`、`CUP_STACKING_PROPOSAL.md` | 交接、研究筆記、P5 決策與歷史提案 | 工作區根目錄 |
| `report/` | 英文技術報告初稿 `report_draft.md` 與數字出處 `SOURCES.md` | 工作區 `report/` |
| `experiment_records/` | 報告用實驗紀錄、CSV、loss 曲線資料、`build_records.py` | 工作區 `experiment_records/` |
| `p5c/` | E69 回正示範控制器、試錄入口、離線測試及驗收紀錄。大型試錄資料集留在原工作區 | 工作區 `p5c/` |
| `offline-checks/` | 離線測試、等價檢查、比較工具，以及各版改動前的程式副本（`pre-v7*`） | 工作區 `offline-checks/` |
| `diagnostics/` | 錄製與 rollout 診斷的 JSON／JSONL（不含 PNG 圖，約 120 MB 未收） | 工作區 `diagnostics/` |
| `logs/` | 工作區所有 `*.log`（錄製、訓練、驗證、試跑、離線檢查） | 工作區根目錄 |
| `stores/` | `scripts/store.py` 的驗證 store（含覆蓋圖） | repo `stores/` |
| `rollouts/` | `outputs/rollout/*.jsonl` 評估紀錄（V5 compare 需要） | repo `outputs/rollout/` |

## 在新電腦還原

先依課程文件建立環境（repo 目錄名稱須為 `physical-ai26-course-project`），再在 repo 根目錄執行。`-n` 會保留已存在的檔案。

```bash
cp -n local_workspace/{*.sh,*.py,act-cu128.txt,P5_RUNBOOK.md,PROJECT_HANDOFF.md,LOCAL_EVAL_HANDOFF.md,RESEARCH_METHODS.md,CUP_STACKING_PROPOSAL.md} ../
mkdir -p ../experiment_records ../offline-checks ../diagnostics stores outputs/rollout
cp -rn local_workspace/experiment_records/. ../experiment_records/
mkdir -p ../report && cp -rn local_workspace/report/. ../report/
cp -rn local_workspace/offline-checks/. ../offline-checks/
mkdir -p ../p5c && cp -rn local_workspace/p5c/. ../p5c/
cp -n local_workspace/diagnostics/* ../diagnostics/
cp -n local_workspace/logs/*.log ../
cp -rn local_workspace/stores/. stores/
cp -n local_workspace/rollouts/*.jsonl outputs/rollout/
```

## 不在快照內

- E65 完整重算需要本機 outputs/p5/w、兩組 glows-results 備份及原始 stores。快照附分析表、結果圖及腳本。E65.sha256 需在原工作區驗證。

- HF 公開原始 Parquet 需依固定版本另取。三模型曲線已附 PNG 與 JSON，重畫需另備訓練集對應末版設定及 `glows-results/p3/` 的日誌與設定。

- **資料集**（`datasets/local/*`，例如 `cup_v5_eval` 約 680 MB）與 **checkpoint**（`outputs/train/*`，每個 `pretrained_model` 約 198 MB）太大，不放 Git。需另外上傳（例如 Hugging Face）或直接複製，放回 repo 的 `datasets/local/`、`outputs/train/`。
- 診斷 PNG 圖、錄製影片、課程 PDF、安裝日誌與虛擬環境。

使用者工作區與此目錄不會自動同步。更新前先用 `diff` 比對兩份檔案，再提交要保留的變更。驅動工具僅供需要時手動使用。
