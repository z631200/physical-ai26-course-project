# Cup Stacking 本機工作區快照

先讀 [PROJECT_HANDOFF.md](PROJECT_HANDOFF.md)，結果總覽在第 0 節。這裡保存本機工作區（repo 的上一層目錄 `~/桌面/phyai_team`）的快照，最近一次更新為 2026-12-18。原始腳本預期與 `physical-ai26-course-project/` 目錄並列，請從上一層啟動。

## 內容

| 位置 | 內容 | 還原到 |
|---|---|---|
| `*.py`、`*.sh`、`act-cu128.txt` | 錄製、狀態機（V2–V7）、診斷、環境工具 | 工作區根目錄 |
| `PROJECT_HANDOFF.md`、`RESEARCH_METHODS.md`、`CUP_STACKING_PROPOSAL.md` | 交接、研究筆記、早期提案 | 工作區根目錄 |
| `report/` | 英文技術報告初稿 `report_draft.md` 與數字出處 `SOURCES.md` | 工作區 `report/` |
| `experiment_records/` | 報告用實驗紀錄、CSV、loss 曲線資料、`build_records.py` | 工作區 `experiment_records/` |
| `offline-checks/` | 離線測試、等價檢查、比較工具，以及各版改動前的程式副本（`pre-v7*`） | 工作區 `offline-checks/` |
| `diagnostics/` | 錄製與 rollout 診斷的 JSON／JSONL（不含 PNG 圖，約 120 MB 未收） | 工作區 `diagnostics/` |
| `logs/` | 工作區所有 `*.log`（錄製、訓練、驗證、試跑、離線檢查） | 工作區根目錄 |
| `stores/` | `scripts/store.py` 的驗證 store（含覆蓋圖） | repo `stores/` |
| `rollouts/` | `outputs/rollout/*.jsonl` 評估紀錄（V5 compare 需要） | repo `outputs/rollout/` |

## 在新電腦還原

先依課程文件建立環境（repo 目錄名稱須為 `physical-ai26-course-project`），再在 repo 根目錄執行。`-n` 會保留已存在的檔案。

```bash
cp -n local_workspace/{*.sh,*.py,act-cu128.txt,PROJECT_HANDOFF.md,RESEARCH_METHODS.md,CUP_STACKING_PROPOSAL.md} ../
mkdir -p ../experiment_records ../offline-checks ../diagnostics stores outputs/rollout
cp -rn local_workspace/experiment_records/. ../experiment_records/
mkdir -p ../report && cp -rn local_workspace/report/. ../report/
cp -rn local_workspace/offline-checks/. ../offline-checks/
cp -n local_workspace/diagnostics/* ../diagnostics/
cp -n local_workspace/logs/*.log ../
cp -rn local_workspace/stores/. stores/
cp -n local_workspace/rollouts/*.jsonl outputs/rollout/
```

## 不在快照內

- **資料集**（`datasets/local/*`，例如 `cup_v5_eval` 約 680 MB）與 **checkpoint**（`outputs/train/*`，每個 `pretrained_model` 約 198 MB）太大，不放 Git。需另外上傳（例如 Hugging Face）或直接複製，放回 repo 的 `datasets/local/`、`outputs/train/`。
- 診斷 PNG 圖、錄製影片、課程 PDF、安裝日誌與虛擬環境。

使用者工作區與此目錄不會自動同步。更新前先用 `diff` 比對兩份檔案，再提交要保留的變更。驅動工具僅供需要時手動使用。
