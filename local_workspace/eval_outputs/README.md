# 評估原始紀錄（供換電腦重跑分析）

2026-12-21 自 `physical-ai26-course-project/outputs/` 複製，C7 於 13:00、P6 於 21:40 補入。課程 repo 的 `.gitignore` 排除 `outputs/`，所以另存於此。

| 目錄 | 實驗 |
|---|---|
| `v5_ckpt_dev/b1`、`b2` | P1-A、P1-B（E50、E52） |
| `v78_c2_dev/p3` | P3-C（E56） |
| `p4/{v3,v5,v78}` | P4（E57） |
| `p5/a`、`p5/w`、`p5/t-dev`、`p5/t-formal` | P5-A、P5-W、P5-T（E63、E65、E67、E68） |
| `p5/c/{v5,c1}` | C1 正式評估（C5） |
| `p5/c7/{v5,c1}` | C7 閉環交叉推論，含第 200、300 步的雙鏡頭與關節輸入 `*.npz` 及實際動作 `*_actions.npy`；`c1_init_failed` 只留初始化失敗那次的日誌 |
| `p6/dev`、`p6/dev-overlap` | P6 雙開短測與重疊測試（seed 20261231、20261232） |
| `p6/eval/{v5,t15,v150}` | P6 正式評估（seed 20261230）：V5 25/50、T15 34/50、V5-150 45/50；含 GPU 取樣 |
| `rollout/` | 官方帶時間戳的 rollout 紀錄 |

每個評估目錄保留 `official.jsonl`、`diag.jsonl`、`rollout.log`、`command.txt`、`compare/` 與雜湊清單。

**沒有收進來的內容**
- `pretrained_model/` 權重副本（約 5.2 GB）
- `shots/` 截圖（約 736 MB）

因為沒有權重，E65、E68、C7 等包含權重項目的 `sha256sum -c` 會在權重項目上失敗。C7 的其餘 80 個輸出檔已核對與 `C7.sha256` 一致。P6 另排除 `pid` 暫存檔。重跑分析、重畫圖表及重建逐集表不受影響。

**還原**　分析腳本讀的是課程 repo 的 `outputs/`。在課程 repo 根目錄執行：

```bash
mkdir -p outputs && cp -an local_workspace/eval_outputs/. outputs/ && rm -f outputs/README.md
```

`-n` 不覆寫既有檔案。雲端訓練日誌在 `local_workspace/glows-results/`，相對路徑與工作區相同。
