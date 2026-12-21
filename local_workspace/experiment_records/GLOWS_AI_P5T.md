# Glows.ai｜P5-T 續訓操作手冊

[研究設計與離線驗收](p5/continuation/README.md)。以下分段執行。這次只備妥命令。使用上次的 Snapshot，新 VM 的 Host、Port 以當次 Access 為準。訓練包 1,378,713,600 bytes，保留至少 6 GiB 可用空間。不要在 VM 內執行本機下載命令。

## 1 本機 cheng 上傳

輸入 Host 時只填網域，不含 glows@。保留這個終端機供下載使用。

```bash
cd ~/桌面/phyai_team/glows-p5t && sha256sum -c p5t.tar.sha256
read -rp 'SSH Host: ' GL_HOST
read -rp 'SSH Port: ' GL_PORT
GL_REMOTE="glows@$GL_HOST"
test "$USER" = cheng && sha256sum -c p5t.tar.sha256 &&
ssh -p "$GL_PORT" "$GL_REMOTE" 'mkdir ~/p5t' &&
rsync -avP -e "ssh -p $GL_PORT" p5t.tar p5t.tar.sha256 "$GL_REMOTE:p5t/" &&
ssh -p "$GL_PORT" "$GL_REMOTE" 'cd ~/p5t && sha256sum -c p5t.tar.sha256'
```

若目錄已存在，先查看內容。只有上傳中斷且目錄未解包時，重做 rsync 與遠端校驗。看到 p5t.tar: OK 後另開本機終端機用 Access 頁面的 SSH Command 登入。

## 2 VM glows 解包及建立 tmux

```bash
cd ~/p5t && df -h . && sha256sum -c p5t.tar.sha256 &&
test ! -e SHA256SUMS && tar -xf p5t.tar &&
sha256sum -c SHA256SUMS && tmux new-session -A -s p5t
```

## 3 VM 的 p5t tmux 內檢查環境，無訓練

```bash
cd ~/p5t &&
conda activate env_isaaclab &&
{
  export ACT_ENV="$HOME/p3-e54/physical-ai26-course-project/.act"
  if ! test -f "$ACT_ENV/bin/activate"; then
    export ACT_ENV="$HOME/p5-e61/physical-ai26-course-project/.act"
  fi
  source "$ACT_ENV/bin/activate"
} &&
export PYTHONPATH="$ACT_ENV/lib/python3.11/site-packages${PYTHONPATH:+:$PYTHONPATH}" &&
nvidia-smi &&
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count()==1; print(torch.cuda.get_device_name(0))' &&
bash run-t.sh dry-run && bash run-t.sh check
```

須看到 RESTORE PASS step=56170 AdamW=153、torch_cuda_rng_state、三筆 INFERENCE PASS cuda 及 OFFLINE CHECK PASS。若有錯誤先停止。新 tmux shell 需重新做這一步。

## 4 VM 試跑，收到開跑指示後才做

```bash
cd ~/p5t && bash run-t.sh smoke
```

預期 20 個新增更新、4 筆 loss，產生 p5t_smoke.sha256 及 056190。確認 Completed p5t_smoke 再繼續。

## 5 VM 正式續訓，另行啟動

```bash
cd ~/p5t && bash run-t.sh train
```

進度條分母是新增的 168510，日誌使用全域步數。正式重新從 056170 開始。共三次存檔、337 筆 loss。輸出已存在時拒絕覆寫。若異常中止，保留目錄與日誌，先判斷最後完整的 checkpoint，不要直接再跑一次。

按 Ctrl+B 再按 D 離開 tmux。另開 SSH 監看或重新連線。

```bash
cd ~/p5t
tail -c 3000 cup_p5t_r1-train.log | tr '\r' '\n' | tail -10
tmux capture-pane -pt p5t | tail -12
tmux attach-session -d -t p5t
```

## 6 VM 完成確認

看到 Completed cup_p5t_r1 at 224680 再驗證。End of training 後仍需檢查及雜湊時間。

```bash
cd ~/p5t && test "$(wc -l < cup_p5t_r1.sha256)" -eq 34 &&
sha256sum -c --quiet cup_p5t_r1.sha256 && echo 'VM BACKUP VERIFIED'
```

## 7 本機 cheng 下載及驗收

回到第 1 步的本機終端機。若換終端機，先重新設定 GL_HOST、GL_PORT、GL_REMOTE。只抓訓練輸出，不重抓原始資料或起點。

```bash
test "$USER" = cheng && test -n "$GL_PORT" && test -n "$GL_REMOTE" &&
cd ~/桌面/phyai_team &&
n=cup_p5t_r1 && base="physical-ai26-course-project/outputs/train/$n" &&
mkdir -p "glows-results/p5t/$base" &&
rsync -avP -e "ssh -p $GL_PORT" "$GL_REMOTE:p5t/$n.sha256" "$GL_REMOTE:p5t/$n-train.log" glows-results/p5t/ &&
rsync -avP -e "ssh -p $GL_PORT" "$GL_REMOTE:p5t/$base/" "glows-results/p5t/$base/" &&
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=4 physical-ai26-course-project/.venv/bin/python -I offline-checks/p5t_return.py
```

看到 FULL BACKUP PASS 再考慮 Release VM。回傳驗收涵蓋 34 項雜湊、三份存檔、全域步數、AdamW、有限 loss、last 連結和各版三集推論。Isaac Sim 留在本機另行執行。
