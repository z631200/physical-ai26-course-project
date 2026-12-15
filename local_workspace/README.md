# Cup Stacking 本機工作區

先讀 [PROJECT_HANDOFF.md](PROJECT_HANDOFF.md)。這裡保存本機工具與交接文件的快照。原始腳本預期與 `physical-ai26-course-project/` 目錄並列，請從上一層啟動。交接文件中的 Git 版本與工具位置記錄的是建立這份快照之前的狀態。

若新電腦已依課程文件建立環境，且 repo 目錄名稱為 `physical-ai26-course-project`，可在 repo 根目錄執行以下指令還原缺少的檔案。已存在的檔案會保留。

```bash
cp -n local_workspace/{*.sh,*.py,act-cu128.txt,PROJECT_HANDOFF.md} ../
cd ..
bash record-cups.sh --help
```

資料集、影片、安裝日誌、課程 PDF 與虛擬環境不隨快照保存。使用者工作區與此目錄不會自動同步，更新前先用 `diff` 比對兩份檔案，再將要保留的變更提交。驅動工具僅供需要時手動使用。
