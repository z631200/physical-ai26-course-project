# 評估原始紀錄（供換電腦重跑分析）

2026-12-21 自 `physical-ai26-course-project/outputs/` 複製。課程 repo 的 `.gitignore` 排除 `outputs/`，所以另存於此。

| 目錄 | 實驗 |
|---|---|
| `v5_ckpt_dev/b1`、`b2` | P1-A、P1-B（E50、E52） |
| `v78_c2_dev/p3` | P3-C（E56） |
| `p4/{v3,v5,v78}` | P4（E57） |
| `p5/a`、`p5/w`、`p5/t-dev`、`p5/t-formal` | P5-A、P5-W、P5-T（E63、E65、E67、E68） |
| `p5/c/{v5,c1}` | C1 正式評估 |
| `rollout/` | 官方帶時間戳的 rollout 紀錄 |

每個評估目錄保留 `official.jsonl`、`diag.jsonl`、`rollout.log`、`command.txt`、`compare/` 與雜湊清單。

**沒有收進來的內容**
- `pretrained_model/` 權重副本（約 5.2 GB）
- `shots/` 截圖（約 736 MB）
- 執行中的 C7（`p5/c7/`，以及兩份 12-21 12:24、12:38 的 rollout 紀錄）

因為沒有權重，E65、E68 等包含權重項目的 `sha256sum -c` 會失敗。重跑分析、重畫圖表及重建逐集表不受影響。

**還原**　分析腳本讀的是課程 repo 的 `outputs/`。在課程 repo 根目錄執行：

```bash
mkdir -p outputs && cp -an local_workspace/eval_outputs/. outputs/ && rm -f outputs/README.md
```

`-n` 不覆寫既有檔案。雲端訓練日誌在 `local_workspace/glows-results/`，相對路徑與工作區相同。
