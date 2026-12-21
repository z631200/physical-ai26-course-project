# P5-A4｜Glows.ai 訓練操作手冊

[A3 已通過](p5/A3.md)。本機已驗證 V5 056170、A3 三份清單及 A4 傳輸包。尚未連線、租機或開始訓練。這份手冊只將 A4 移到 VM，A5 仍用本機。沿用 [P3 實測環境與排錯](GLOWS_AI_P3.md)，新 VM 的供應、費率及預裝版本需現場確認。純訓練用 SSH，無需 VNC 或啟動模擬。

下載持續過慢時，參考 [A5–A6 雲端評估備案](GLOWS_AI_P5_FALLBACK.md)。此備案尚未啟用。

## 1　確認 VM 和上傳（本機）

先查舊 VM 是否仍存在、有無計費及備份。可用時優先沿用原有環境。新 VM 優先找上次成功的單張 RTX 6000 Ada、Ubuntu 24.04、Isaac Sim 5.1.0／Isaac Lab 2.3.2 映像（當時為 TW-04、img-nlb95mqg）。只要查閱 SSH 的 Service Port 與 User@Host，密碼在 SSH 提示時輸入。每個新本機終端都要重新設定變數。

```bash
cd /home/cheng/桌面/phyai_team/glows-p5a
read -rp 'SSH Service Port: ' GL_PORT
read -rp 'User@Host: ' GL_REMOTE
sha256sum -c p5-e61.tar.sha256 &&
ssh -p "$GL_PORT" "$GL_REMOTE" 'nvidia-smi && df -h "$HOME" && command -v rsync && command -v tmux && mkdir -p ~/p5-e61 && test ! -e ~/p5-e61/SHA256SUMS' &&
rsync -avP -e "ssh -p $GL_PORT" p5-e61.tar p5-e61.tar.sha256 "$GL_REMOTE:p5-e61/"
```

若上傳中斷，重跑 rsync。若已解包，先查現有進度。上傳完成後登入。

```bash
ssh -p "$GL_PORT" "$GL_REMOTE"
```

## 2　解包並建立持久終端（VM）

```bash
cd ~/p5-e61 &&
sha256sum -c p5-e61.tar.sha256 &&
test ! -e SHA256SUMS &&
tar -xf p5-e61.tar &&
sha256sum -c SHA256SUMS &&
tmux new-session -s p5-a4
```

應有整包及包內 13 個 OK。SSH 斷線後重新登入，使用 `tmux ls`、`tmux attach-session -d -t p5-a4`。先看進度，勿重跑。主動離開用 Ctrl+B 再按 D。

## 3　環境（VM 的 tmux 內）

```bash
cd ~/p5-e61
conda activate env_isaaclab
command -v ffmpeg
python -c 'import sys,torch,torchvision; print(sys.version,torch.__file__,torch.__version__,torchvision.__version__); assert sys.version_info[:2]==(3,11) and torch.__version__=="2.7.0+cu128" and torch.cuda.is_available(); print(torch.ones(1,device="cuda"))'
```

若缺 FFmpeg，在有權限的 Ubuntu VM 執行 `sudo apt-get update && sudo apt-get install -y ffmpeg`。Python、Torch 或 CUDA 檢查失敗先停，核對 Conda、映像及模組來源。不要清空 PYTHONPATH、跑 uv sync 或再下載整套 CUDA。nvidia-smi 顯示的 CUDA 上限可與 torch 的 12.8 不同。

**沿用舊 VM 或已建好的 A4 環境**，自動選擇既有環境。若兩者皆不存在才會建立新 .act。

```bash
cd ~/p5-e61
export ACT_ENV="$HOME/p5-e61/physical-ai26-course-project/.act"
old="$HOME/p3-e54/physical-ai26-course-project/.act"
if test -f "$ACT_ENV/bin/activate"; then
  source "$ACT_ENV/bin/activate"
elif test -f "$old/bin/activate"; then
  export ACT_ENV="$old"
  source "$ACT_ENV/bin/activate"
else
  python -m venv --system-site-packages "$ACT_ENV" &&
  source "$ACT_ENV/bin/activate" &&
  python -m pip install 'torch==2.7.0+cu128' 'torchvision==0.22.0+cu128' 'lerobot==0.4.4' 'torchcodec==0.5' 'opencv-python-headless==4.11.0.86'
fi
```

確認安裝成功再繼續。若安裝中斷，確認目前為新建的 A4 .act 後重跑 pip 行。不要直接修改 P3 舊環境。沿用舊環境時保持 ACT_ENV 匯出。新開 shell 需重新執行本節。

```bash
export PYTHONPATH="$ACT_ENV/lib/python3.11/site-packages${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_HOME="$HOME/p5-e61/torch"
test "$VIRTUAL_ENV" = "$ACT_ENV" &&
test -x "$ACT_ENV/bin/lerobot-train" &&
python -c 'import torch,torchvision,torchcodec,lerobot,numpy; from importlib.metadata import version; print(torch.__file__,torchvision.__file__,numpy.__version__); assert version("lerobot")=="0.4.4" and torch.cuda.is_available()' &&
python check-act.py
```

必須看到 synthetic ACT forward / backward / AdamW OK。若 torch.hub 或 torchvision 異常，先在新 shell 恢復 Conda 再選 .act。pip 衝突需核對實際 import 及測試。本環境不供 Isaac Sim 評估使用。

## 4　先試跑，再正式訓練（同一 tmux）

```bash
cd ~/p5-e61
bash run-act-vm.sh smoke
```

確認 Completed p5a_r1_smoke / 20 steps、loss 有限、沒有解碼錯誤，才執行下一行。正式訓練獨立初始化。

```bash
bash run-act-vm.sh train
```

資料 cup_p5a_hybrid_r1 共 50 集、48,781 幀。固定 seed 123、batch 4、workers 4、lr 1e-5、chunk 100、執行長度 100、無影像增強、關閉 Hub 與 W&B。共 56,170 更新，約 4.61 遍。上次 P3 純訓練 35:36，未含建機和傳輸。另一 SSH 可用 `tail -f ~/p5-e61/cup_p5a_hybrid_r1-train.log`。中斷先查 tmux、日誌及 training_state，勿刪除或從頭覆寫。

## 5　驗收與回傳

VM 看到 Completed cup_p5a_hybrid_r1 / 56170 steps 後執行。

```bash
cd ~/p5-e61
n=cup_p5a_hybrid_r1
sha256sum -c --quiet "$n.sha256" &&
wc -l "$n.sha256" "$n-final.sha256" &&
readlink -f "physical-ai26-course-project/outputs/train/$n/checkpoints/last"
```

預期完整 56 筆、末版加日誌 8 筆，last 指向 056170。保存五份 checkpoint，含更新步數、optimizer 和 RNG。回到原本的**本機**終端，先取回末版與日誌，避免前次 25–45 KB/s 的下載瓶頸。

```bash
cd /home/cheng/桌面/phyai_team
mkdir -p glows-results/p5a
cd glows-results/p5a
n=cup_p5a_hybrid_r1
p="physical-ai26-course-project/outputs/train/$n/checkpoints/056170/pretrained_model"
mkdir -p "$p"
rsync -avP -e "ssh -p $GL_PORT" "$GL_REMOTE:p5-e61/$n-final.sha256" "$GL_REMOTE:p5-e61/$n.sha256" "$GL_REMOTE:p5-e61/$n-train.log" ./ &&
rsync -avP -e "ssh -p $GL_PORT" "$GL_REMOTE:p5-e61/$p/" "$p/" &&
test "$(wc -l < "$n-final.sha256")" -eq 8 &&
sha256sum -c "$n-final.sha256"
```

中斷後重跑上述 rsync，檔名存在無法證明傳完。若校驗不符，加上 `--checksum` 再同步。完整備份可在相同本機終端執行下列命令，或使用已確認可還原的 VM 快照。留意等待費用。

```bash
base="physical-ai26-course-project/outputs/train/$n"
rsync -avP -e "ssh -p $GL_PORT" "$GL_REMOTE:p5-e61/$base/" "$base/" &&
sha256sum -c --quiet "$n.sha256"
```

回傳後按 [A4 驗收](../P5_RUNBOOK.md)重載處理器及模型，核實第 0、25、49 集輸出有限且形狀 (1,100,8)，確認 112 筆 loss、權重雜湊、訓練設定和備份。記錄雲端及本機路徑，A5 使用驗收通過的 glows-results/p5a 末版。完整備份及費用確認後再決定是否釋放 VM。切勿將 SSH 密碼、私鑰或存取權杖寫進日誌。
