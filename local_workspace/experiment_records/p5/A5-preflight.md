# A5 本機預檢通過，尚未啟動正式評估

2026-12-20。A4 完整清單 56/56 PASS。V5 及 Hybrid R1 皆使用 056170，權重 SHA-256 前 12 碼分別為 963cbf4ed7aa 與 a08445b5b9ea。兩組的來源、store、官方 evaluator 和 rollout.py 已核對。預檢時 seed 20261221 未使用，DISPLAY=:1，RTX 5070 Ti 可用 14,260 MiB，磁碟可用 704 GiB。

自測只讀 P4，50 對 V5 18、V7.8-C2 17，雙成 6、僅候選 11、僅 V5 12、雙敗 21，雙側 p=1。缺集、情境不一致與既有分析目錄保護符合預期。未建立正式輸出。

在工作區根目錄執行。前兩行唯讀，第三行啟動兩個依序執行的模擬器視窗，約 65–80 分鐘。每組 50 回合，h100、TE 關，20 秒。輸出在課程 repo 的 outputs/p5/a/{v5,hybrid}。完成後依手冊 A6 分析。

```bash
physical-ai26-course-project/.venv/bin/python -I offline-checks/p5_check.py --selftest &&
bash run-p5.sh --stage a --seed 20261221 --dry-run &&
(set -C; bash run-p5.sh --stage a --seed 20261221 > p5-a-run.log 2>&1)
```

若中斷，保留現場。僅在 V5 通過且 hybrid 目錄從未建立時可用 --resume-hybrid，另建日誌。兩組已開始時不得覆寫或補抽。
