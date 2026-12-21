# E70｜C2 離線整併驗收與 C3 操作

2026-12-21 台北。**C2 PASS，正式資料尚未錄製。** [C1 驗收](../../../p5c/C1.md) · [後續計畫](../../../p5c/NEXT.md) · [50 列來源表](sources.csv) · [機器驗收](PASS.json) · [覆蓋結果](verify.log) · [雜湊](E70.sha256)

## C2 已驗收項目

- 核對 E69 記錄與試錄資料、封存 [V5 來源](v5.sha256)。位於工作區 p5c/scratch/c2 的隔離演練使用 V5 原 40 集 35,817 幀與 r2 試錄 10 集 9,583 幀，共 45,400 幀。禁止當正式集或訓練來源。正式端只接受固定路徑的全新 formal 紀錄，首幀、光照、任務與前四段逐幀配對。
- [整併器](../../../p5c/merge.py) 按 V5 原順序輸出。來源表 start 從 1 起，其他索引從 0 起，幀區間不含右端，杯位為保存首幀。雙鏡頭 AV1 每 10 集分檔，保留壓縮封包、重排時間戳。來源及輸出逐幀解碼比較 YUV420P，front、wrist 各 45,400 幀完全一致。確認 60 Hz、640×480、檔案邊界、索引、時間、任務字串及所有非索引資料欄位。
- 使用 LeRobot 重算逐集數值統計，影像沿用編碼前的逐集統計，按新組合重新彙總。主要欄位均值、標準差與極值複核最大差小於 3×10⁻⁹。TorchCodec 隨機讀取每集首、中、末共 150 點，動作 100 步、跨集遮罩、ACT CPU 前處理和動作反正規化通過。最初單筆測試缺批次維度，改用 default_collate 後重跑全流程。漏集、錯序、來源重複及影像錯位測試皆拒絕。
- [課程 ingest、verify](coverage.json) 使用獨立 store 和 my_specs/object_pose.ttl。50 個不同起點與動作序列，兩杯各 9/9 格，最低 2 筆。48 集兩杯均在界內，格對一次 21 組、至少兩次 13 組。原 V5 索引 18 的藍杯及 34 的粉杯保存首幀 X 分別超界約 2.21、0.57 mm，該杯該筆未計覆蓋。保留 [藍杯圖](object_pose__blue_cup.png) 和 [粉杯圖](object_pose__pink_cup.png)。正式集須重驗。
- [正式入口](../../../p5c/record_formal.py) 保留 E69 錄製迴圈，改用正式路徑、標記與固定十個編號。已做靜態比對、語法及離線預檢。未在 Isaac Sim 啟動正式入口，十集連續重置的實際重現性留待 C3 確認。

## C3 執行命令，另行啟動

從工作區根目錄執行。只有 check 已執行。各行成功才進下一步，record 會啟動本機 GPU，後兩步使用 CPU。

```bash
cd ~/桌面/phyai_team &&
bash p5c/c3.sh check &&
bash p5c/c3.sh record &&
bash p5c/c3.sh merge &&
bash p5c/c3.sh verify
```

1. check 核對凍結檔案與輸出位置。record 使用官方 recorder 和 seed 505，1、11、21、31、41 為 +25 mm，6、16、26、36、46 為 +40 mm。保留 p5c/formal_r1 下的 sim.log、diag.jsonl、獨立十集及 raw.sha256。失敗停止，不補抽、不覆寫。
2. merge 先比對 E69 指標，見 measurements.json。檢查 10 集全部成功、無掉杯或再失準、每集 ≤1,200 步和源資料配對。依正式幀數整併，全套驗收後才移至 physical-ai26-course-project/datasets/local/cup_p5c_recovery。確認 merge/sources.csv 只有正式十集和 V5 來源，總幀數為 35,817 加正式十集保存幀數。
3. verify 建立同名獨立 store。核對 merge/ 下的 PASS.json、coverage.json、verify.log 及 store 的 figures。逐項說明與 E69 差異、越界及警告，另存 C3 報告及雜湊。任何異常均保留現場，不自行換起點或借試錄補齊。C3 結束後不自動訓練。

## 重做 C2，僅限有原始資料的工作區

```bash
(
  set -e
  source p5c/offline_env.sh
  run="c2$(date +%s)"
  physical-ai26-course-project/.venv/bin/python -IBu p5c/merge.py offline --run "$run"
  bash p5c/coverage.sh offline "$run"
)
```

需保留 V5、E69 診斷及試錄資料。快照不含大型影片與暫存整併集。E70.sha256 從工作區根目錄驗證，dataset.sha256 僅驗原演練輸出。
