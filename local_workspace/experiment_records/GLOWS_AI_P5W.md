# Glows.ai｜P5-W 分階段加權抽樣操作手冊

本機打包和 CPU 驗收已完成。訓練包約 783 MiB，含 A3 全集、預訓練 backbone、抽樣表、啟動和驗收程式。使用新目錄 ~/p5w，本機輸出為 glows-results/p5w。請依序執行。雲端驗收、試跑和正式訓練為三個獨立命令。[實驗設計和判準](p5/weighted/README.md)

## 1. 本機上傳

從 Snapshot 還原原 RTX 6000 Ada 訓練環境後，用該次 Access 的 SSH Service Port 和 User@Host。保留此終端供下載。舊端點可能已改變。

```bash
cd /home/cheng/桌面/phyai_team/glows-p5w
read -rp 'SSH Service Port: ' GL_PORT
read -rp 'User@Host: ' GL_REMOTE
sha256sum -c p5w.tar.sha256 &&
ssh -p "$GL_PORT" "$GL_REMOTE" 'nvidia-smi && df -h "$HOME" && mkdir -p ~/p5w && test ! -e ~/p5w/SHA256SUMS' &&
rsync -avP -e "ssh -p $GL_PORT" p5w.tar p5w.tar.sha256 "$GL_REMOTE:p5w/" &&
ssh -p "$GL_PORT" "$GL_REMOTE"
```

若已在 ~/p5w 解包，直接登入檢查進度。SSH 斷線後用 `tmux attach-session -d -t p5w` 接管。

## 2. VM 解包

```bash
cd ~/p5w &&
sha256sum -c p5w.tar.sha256 &&
test ! -e SHA256SUMS &&
tar -xf p5w.tar &&
sha256sum -c SHA256SUMS &&
tmux new-session -s p5w
```

## 3. tmux 內檢查環境和資料

```bash
cd ~/p5w
conda activate env_isaaclab
export ACT_ENV="$HOME/p3-e54/physical-ai26-course-project/.act"
if ! test -f "$ACT_ENV/bin/activate"; then
  export ACT_ENV="$HOME/p5-e61/physical-ai26-course-project/.act"
fi
source "$ACT_ENV/bin/activate" &&
export PYTHONPATH="$ACT_ENV/lib/python3.11/site-packages${PYTHONPATH:+:$PYTHONPATH}" &&
python -c 'import torch,torchvision,torchcodec; print(torch.__version__,torch.cuda.get_device_name(0)); assert torch.__version__=="2.7.0+cu128" and torch.cuda.device_count()==1' &&
bash run-weighted.sh dry-run &&
bash run-weighted.sh check
```

預期結果為 PASS、224680 個索引、80 個實際解碼起點。若舊 .act 都不存在，參考 [A4 環境建立](GLOWS_AI_P5A.md)第 3 節，將新環境路徑改成 ~/p5w/physical-ai26-course-project/.act。保留 Conda 加入的路徑。若 0.4.4 訓練檔雜湊不同，先比對實際程式，確認抽樣插入位置。採用原映像和 A4 的 pip 版本可降低差異。

## 4. 20 步試跑（會訓練）

```bash
cd ~/p5w
bash run-weighted.sh smoke
```

檢查 P5W verified starts=80 以及 Completed p5w_smoke / 20 steps。試跑以獨立目錄存檔。正式入口校驗試跑產物。

## 5. 正式訓練（獨立初始化）

```bash
cd ~/p5w
bash run-weighted.sh train
```

預估純訓練約 36–45 分鐘，依實際吞吐為準。另一 SSH 視窗可執行 `tail -f ~/p5w/cup_p5w_r1-train.log`。Ctrl+B 再按 D 可離開 tmux。若中斷，先查 tmux 與 checkpoint 完整性，保留現場。啟動器會拒絕覆寫，完整續訓需依實際訓練狀態另行處理。

預期 P5W verified starts=224680，phase_counts 為 [58042, 38000, 7750, 38236, 42215, 13686, 6750, 20001]。正式 loss 應有 112 筆有限值，五份存檔為 011234、022468、033702、044936、056170。看到 Completed cup_p5w_r1 / 56170 steps 後在 VM 驗證。

```bash
cd ~/p5w
sha256sum -c --quiet cup_p5w_r1.sha256 &&
wc -l cup_p5w_r1.sha256 cup_p5w_r1-final.sha256
```

## 6. 本機下載並驗收

回到第 1 節設定連線變數的本機終端。若仍在 SSH，先離開 tmux，再退出 SSH。先傳末版與日誌，接著補齊續訓檔。

```bash
cd /home/cheng/桌面/phyai_team
mkdir -p glows-results/p5w
cd glows-results/p5w
n=cup_p5w_r1
base="physical-ai26-course-project/outputs/train/$n"
p="$base/checkpoints/056170/pretrained_model"
mkdir -p "$p"
rsync -avP -e "ssh -p $GL_PORT" "$GL_REMOTE:p5w/$n-final.sha256" "$GL_REMOTE:p5w/$n.sha256" "$GL_REMOTE:p5w/$n-train.log" ./ &&
rsync -avP -e "ssh -p $GL_PORT" "$GL_REMOTE:p5w/$p/" "$p/" &&
test "$(wc -l < "$n-final.sha256")" -eq 8 &&
sha256sum -c "$n-final.sha256" &&
rsync -avP -e "ssh -p $GL_PORT" "$GL_REMOTE:p5w/$base/" "$base/" &&
test "$(wc -l < "$n.sha256")" -eq 56 &&
sha256sum -c --quiet "$n.sha256" &&
test "$base/checkpoints/last" -ef "$base/checkpoints/056170" &&
echo 'FULL BACKUP PASS'
```

最後核對每份 training_step、optimizer、RNG，重載 A3 第 0、25、49 集，確認兩個處理器與 CPU 推論輸出有限且為 (1,100,8)。完成前保留 VM 資料。紀錄實際環境、耗時、費用與雜湊。回到工作區根目錄使用加權版驗收選項。

```bash
cd /home/cheng/桌面/phyai_team
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_DATASETS_CACHE=/tmp/p5w-hf OMP_NUM_THREADS=4 physical-ai26-course-project/.venv/bin/python -I offline-checks/p5a_weights.py --weighted
```

## 在原工作區重建

使用工作區的 A3 原始資料、V5 與 A3 診斷、課程 .venv 和 glows-p5a 內的 ResNet-18 快取執行 `bash glows-p5w/package.sh`。它會重新產生本地封包和對應雜湊。快照只保存程式及抽樣表等小檔，原始資料和大型模型另備。
