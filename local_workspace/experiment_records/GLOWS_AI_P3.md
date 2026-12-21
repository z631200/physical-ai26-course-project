# Glows.ai 使用紀錄與故障排除｜疊杯 P3 ACT

> **2026-12-20 更新**　P3-C 與 P4 已在本機完成。[本機交接](../LOCAL_EVAL_HANDOFF.md) · [P5-A 計畫](../PROJECT_HANDOFF.md#act-next)。§5–6 保留雲端移轉歷史。

2026-12-19（台北）｜資料集 `cup_v78_c2_act`｜課程專案 `physical-ai26-course-project`

**P3-B 已完成 56,170 步訓練。本機已下載末版推論檔，通過雜湊與離線推論驗收。其餘 checkpoint 和續訓狀態仍需完整備份。** P3-C、P4 分別登記於 E56、E57。這份紀錄依本機檔案、使用者提供的 VM 終端輸出及平台截圖整理。主機最後一次畫面為 Running，尚無快照成功或 Released 的紀錄。

| 項目 | 已確認 | 待處理 |
|---|---|---|
| P3-A | E54 全 50 集、47,133 幀、60 Hz。雲端傳輸包 59 檔驗證通過 | 保留原始清單與原始腳本 |
| P3-B | 合成測試、20 步測試、正式訓練成功。五次存檔，訓練日誌已回傳且雜湊相符 | 逐份核對訓練狀態與續訓所需內容 |
| 備份 | 本機有結果清單與部分模型檔。平台有 Take Snapshot 選項 | 確認完整備份與實際費用，再決定釋放時機 |
| P3-C／P4 | 本機完成。V7.8-C2 開發短測 1/5，正式 17/50，V5 正式 18/50 | 後續比較見主交接 §3.5 |

## 1. 主機與連線問題

| 遇到的問題 | 本次處理及判斷 |
|---|---|
| 手冊的 4090 選項無法照用 | 團隊帳號當時在 TW-03、TW-04 的 4090 均找不到可用 VM。選 Official → Virtual Machine → RTX 6000 Ada（TW-04）配 `img-nlb95mqg`。這是當次供應情況。下次先看 Official、Type、區域和映像名稱，My Images 會顯示另一份清單。 |
| VM 有預裝軟體，仍缺工具 | 已有 rsync、tmux、curl。補裝 FFmpeg 6.1.1 和 uv 0.14.0。最後成功路線用 Python venv 與 pip。 |
| SSH 終端機無法輸入 | Ctrl+Q、Esc、Enter、原視窗 detach 都沒有恢復。另開本機終端，使用 Instances → Access → SSH Port 22 的完整命令重新登入，再用下方指令接管。確切原因未確認。 |
| 新終端機變數消失 | `GL_PORT` 和 `GL_REMOTE` 只存在原本的本機 shell。新視窗重填 Service Port 與 User@Host。新實例重新查看 Access。 |
| VM 與本機日誌時間相差約 8 小時 | 保留原始日誌時間，對照台北時間使用 UTC+8。訓練日誌 12:29:46–13:05:23 對應台北約 20:29–21:05。 |

**本次實例**　單 GPU，48 GB VRAM，12 vCPU，80 GB RAM，標示磁碟 100 GB，初檢可用 62 GB。Ubuntu 24.04，驅動 580.126.09，映像標示 Isaac Sim 5.1.0、Isaac Lab 2.3.2。平台費率 0.720 Credit/h。SSH 使用團隊主機 Access 的密碼。帳密及實際連線端點不寫入專案。

**SSH 登入後找回工作階段**

```bash
tmux ls
tmux attach-session -d -t p3-act
```

`-d` 會分離舊終端。回到既有工作階段先看畫面與所在目錄，避免重啟已在跑的工作。純訓練可用 SSH。需要遠端桌面時，課程手冊第 9、15 頁使用 TurboVNC，VM 內部埠為 5901，平台對外埠見 Access。此次尚未驗證 VNC。

## 2. 環境問題與實際修正

**耗時主因是先建了一套完整環境，後來才查 VM 已裝的套件。** 本機 RTX 5070 Ti 的建置流程用於本機，搬到這台 VM 時可沿用既有 GPU 套件。原方案採用課程一般環境及本機的 CUDA 12.8 還原流程，以便對齊 V5。它在這台 VM 上會重複下載大型套件。

| 現象 | 原因與處理 |
|---|---|
| `uv sync --locked` 長時間下載 | 新建的 `.venv` 依課程鎖檔取得 Torch 和 CUDA 12.6 相依套件。再跑 `restore-act-cu128.sh` 會另外取得 CUDA 12.8 套件。改用下方 `.act`。舊 `.venv` 可能只安裝一部分。 |
| `nvidia-smi` 顯示 CUDA 13.0，PyTorch 顯示 12.8 | 前者是驅動支援上限，後者是 PyTorch 建置版本。實際張量運算、反向傳播和 56,170 步訓練通過。 |
| 看見下載進度，檢查仍報 MISSING | `pip install --dry-run` 會解析依賴，也可能下載完整 wheel。`Would install` 只表示預覽。移除該參數正式安裝，確認 `Successfully installed`，再實測 import。 |
| pip 提示 outside environment、Can't uninstall | `.act` 可見外部 Conda 或 Isaac Sim 套件，pip 將新版本裝入 `.act`。應核對實際 import 路徑，單看版本清單不足。 |
| `pip check` 與安裝出現紅字 | 原環境已報缺 usd-core、docstring-parser、PyJWT，另有 lxml、Starlette、packaging 限制。補裝後 NumPy 2.4.6 與 Isaac Lab、部分 NVIDIA 套件、Numba、dex-retargeting、cmeel-boost 的需求衝突，packaging 25.0 與 isaaclab-rl 的要求也衝突。ACT 實測成功，模擬端相容性仍待驗證。 |
| 清除 `PYTHONPATH` 後出現 `No module named 'torchvision'` | 當時照先前建議清除了路徑，影響映像預載模組。曾用 `--no-deps` 補裝 torchvision 0.22.0+cu128（8.7 MB）。 |
| 之後報 `cannot import name '_get_torch_home' from 'torch.hub' (unknown location)` | 重裝 torchvision 仍失敗。重新啟用 Conda、恢復 Isaac Sim 路徑後 torch 與 CUDA 正常。本機打包的 `torch/hub/checkpoints` 是權重快取。當時是否誤載同名目錄，缺乏錯誤當下的模組路徑證據。 |
| 原始 `run-act.sh` 會切回 `.venv` | 另建 `run-act-vm.sh`，啟用 `.act` 並以 `python -m pip freeze` 記錄版本。原始 59 檔受清單保護，修改原件會使校驗失敗。 |

### 這台 VM 的已知可用組合

| 元件 | 實際值 |
|---|---|
| Python、虛擬環境 | Python 3.11.16，`env_isaaclab` 上建立 `.act`，使用 `--system-site-packages` |
| GPU 套件 | torch 2.7.0+cu128、torchvision 0.22.0+cu128、TorchCodec 0.5 |
| ACT 與資料 | LeRobot 0.4.4、datasets 4.8.5、accelerate 1.16.0、av 15.1.0、OpenCV headless 4.11.0.86 |
| 其他訓練套件 | NumPy 2.4.6、pandas 3.1.2、PyArrow 26.0.1、huggingface-hub 0.35.3、protobuf 6.33.6 |
| 已確認的 torch 來源 | `/home/glows/projects/IsaacLab/_isaac_sim/exts/omni.isaac.ml_archive/pip_prebundle/torch/__init__.py` |

**環境分工**　課程手冊第 17–18 頁要求使用獨立 uv 環境前退出 Conda。本次為節省下載改用共用依賴的 venv，依賴 Conda 啟用時加入的路徑。`(.act) (env_isaaclab)` 是本次訓練時的正常提示。模擬使用乾淨的另一個 shell，避免繼承訓練用 NumPy 和路徑。

### 已建好環境後，重新登入的檢查程序

只在新的 VM shell 使用。若已在 `.act` 且路徑曾被清除，先依序執行 `deactivate`、`conda deactivate`，再從下方第一行開始。當前 tmux 中的傳輸或訓練可繼續進行。

```bash
conda activate env_isaaclab
cd ~/p3-e54/physical-ai26-course-project
source .act/bin/activate
export PYTHONPATH="$VIRTUAL_ENV/lib/python3.11/site-packages${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_HOME="$HOME/p3-e54/torch"
python - <<'PY'
import sys, torch, torchvision, torchcodec, lerobot, numpy
print(sys.executable)
print(torch.__file__, torch.__version__, torch.version.cuda)
print(torchvision.__file__, torchvision.__version__)
print(numpy.__file__, numpy.__version__)
assert torch.cuda.is_available()
print(torch.cuda.get_device_name(0))
PY
cd ~/p3-e54
python check-act.py
```

確認 Python 指向 `.act/bin/python`，torch 指到實際的 `torch/__init__.py`，最後出現 `synthetic ACT forward / backward / AdamW OK`。若失敗先查路徑，不要先清空 `PYTHONPATH` 或重裝整套 CUDA。

### 僅新 VM 缺少 .act 時參考

本次先在 `env_isaaclab` 驗證 PyTorch 與 CUDA，再於課程目錄建立下列環境。這是本次操作紀錄，間接依賴仍可能隨日期改變。重建時與正式日誌中的套件版本比對。

```bash
conda activate env_isaaclab
cd ~/p3-e54/physical-ai26-course-project
python -m venv --system-site-packages .act
source .act/bin/activate
python -m pip install "torch==2.7.0+cu128" "torchvision==0.22.0+cu128" \
  "lerobot==0.4.4" "torchcodec==0.5" "opencv-python-headless==4.11.0.86"
```

當次額外補裝命令為 `python -m pip install --no-deps torchvision==0.22.0+cu128 --index-url https://download.pytorch.org/whl/cu128`。新 VM 能正常 import 時可略過。重建後再依前節設定路徑與實測。

## 3. 訓練資料與結果

- [傳輸包清單](../glows-p3a/SHA256SUMS)涵蓋 E54、環境檔、V5 設定、ResNet-18 初始權重、原始腳本等 59 個檔案。包大小 799,580,160 bytes，約 763 MiB。[整包 SHA-256](../glows-p3a/p3-e54.tar.sha256) 已在本機複驗。當次上傳約 2.38 MB/s，耗時 5 分 19 秒。
- [E54 驗收](../p2-collect-verify.log)包含 300 張影像比對，三批各 36／13／1 集，兩杯各 9/9 格。第 10、25 集的[位置超界警告](../store-verify-cup_v78_c2_act.log)已保留。正式資料與試錄分開。
- [本機 VM 啟動腳本](../glows-p3a/run-act-vm.sh)在原始包外。雲端當時另加 `PYTHONPATH` 優先順序，本機副本依賴啟動前的 shell 設定。使用時先依前節設定。腳本在已有同名輸出或日誌時會停止，避免覆寫。若中斷，應先核對 tmux、現有進度和完整的 optimizer、RNG 與步數，再決定如何續訓。

| 驗證階段 | 實際結果 |
|---|---|
| 合成 ACT 測試 | forward、backward、AdamW 通過。loss 62.1596、峰值 1,016 MiB 僅代表合成測試 |
| `bash run-act-vm.sh smoke` | E54 跑 20 步，loss 66.389 → 38.914 → 21.283 → 14.879，存至 `p3_act_smoke/checkpoints/000020`。未見重新載入的終端結果 |
| `bash run-act-vm.sh train` | 獨立初始化，seed 123、batch 4、workers 4、lr 1e-5、chunk／執行長度 100、未啟用 W&B 或 Hub 上傳 |
| 正式曲線 | 112 筆有限 loss，第 500 步 5.476，第 56,000 步 0.044。第 56,170 步完成末版存檔。約 4.77 遍，無獨立驗證集 |
| 存檔 | `011234`、`022468`、`033702`、`044936`、`056170`。固定末版進入後續測試，`last` 指向 `056170` |
| 時間與成本 | 進度列 35:36，26.29 步／秒，依費率推算純訓練約 0.427 Credit。平台截圖某一時刻累計 1.080 Credits。整次費用需查 Billing，包含環境準備及傳輸等待 |

[正式日誌](../glows-results/p3/cup_v78_c2_act-train.log)內有命令、GPU 資訊、pip freeze、設定、各步 loss 和結束紀錄。V5 本機歷時 55:32，末次 loss 0.043。GPU、套件與資料都不同，耗時僅供規劃。疊杯成功率仍需官方 rollout 驗證。

## 4. 模型下載、驗證與備份

**末版下載完成後複驗**　[056170 推論目錄](../glows-results/p3/physical-ai26-course-project/outputs/train/cup_v78_c2_act/checkpoints/056170/pretrained_model/) 7 檔共 206,754,333 bytes 及正式日誌均符合雲端 SHA-256。train_config.json 與 V5 僅差資料集名稱及路徑、job_name 和 output_dir。本機以 CPU 離線嚴格載入 51,602,312 個參數，略過額外下載骨幹初始權重。用 E54 三批各一集（0、36、49）的首幀 front、wrist 和狀態，通過前處理、ACT 推論、後處理。每筆輸出形狀 (1, 100, 8)，全部有限。此為離線載入驗收，疊杯成效待 rollout。011234 仍是中斷殘檔，完整 56 筆結果尚未全數回傳。

**2026-12-19 21:17 台北本機抽查**　[結果清單](../glows-results/p3/cup_v78_c2_act.sha256)共 56 筆，其中正式日誌、011234 與 056170 的 config.json 通過。011234 的 model.safetensors 只有 5,799,936 bytes，雜湊不符。056170 尚為隱藏的暫存檔，其餘檔案待取回。此為當時進度，請用下方指令重新驗證。

| 問題 | 判讀及處理 |
|---|---|
| 上傳快、下載約 25–45 KB/s | 兩次 rsync 都慢，瓶頸原因未確定。約 207 MB 的單份權重在 38 KB/s 下約需 90 分鐘，完整約 2.9 GB 可能超過 20 小時。下載期間仍有 GPU 成本。 |
| 第一次 rsync 出現 SIGINT、code 20、255、Broken pipe | 在手動 Ctrl+C 後出現。`-P` 保留部分檔案，故 011234 即使已有正式檔名仍需補傳。第二次改優先抓 056170 的 pretrained_model，下載中可看到 `.model.safetensors.*`。 |
| `last` 已存在、清單已下載 | 連結和清單可比權重先到。須逐檔檢驗。末版的 7 個推論檔可支援後續測試。完整續訓另需 training_state。 |

**在本機驗證末版**　等該次傳輸結束後執行。預期 7 個 OK。完整清單另包含早期模型，僅下載末版時完整驗證會報缺檔。

```bash
cd ~/桌面/phyai_team/glows-results/p3
grep '/056170/pretrained_model/' cup_v78_c2_act.sha256 | sha256sum -c -
```

**驗證完整成果**　在雲端 `~/p3-e54` 或本機 `~/桌面/phyai_team/glows-results/p3` 內執行。五份 checkpoint 各 11 個檔案，加正式日誌 1 個。連結另外核對。

```bash
sha256sum -c cup_v78_c2_act.sha256
readlink physical-ai26-course-project/outputs/train/cup_v78_c2_act/checkpoints/last
```

**補傳時沿用相同目的地**　只在前一次下載已結束後使用，避免兩個程序同時寫同一份檔案。以下為本機 Bash，輸入該次 Access 的資料。預設只補末版。完整下載時將 `part` 設為空字串，再執行 rsync。

```bash
cd ~/桌面/phyai_team
read -rp 'SSH Service Port: ' GL_PORT
read -rp 'SSH User@Host: ' GL_REMOTE
part=checkpoints/056170/pretrained_model/
rsync -aPR --info=progress2 -e "ssh -p $GL_PORT" \
  "$GL_REMOTE:p3-e54/./physical-ai26-course-project/outputs/train/cup_v78_c2_act/$part" \
  "$GL_REMOTE:p3-e54/./cup_v78_c2_act-train.log" \
  "$GL_REMOTE:p3-e54/./cup_v78_c2_act.sha256" glows-results/p3/
```

**Snapshot 與 Release**　若打算把其餘模型保存在平台，先驗證雲端 56 筆及本機末版 7 筆，並用末版副本完成載入與真實樣本推論。快照會暫停 VM，應避開下載或評估。確認團隊接受快照費用、能恢復資料，再決定是否勾選成功後自動釋放。核對 Snapshots → Available 與 Instances → Released。直接 Release 會失去未備份的 VM 檔案。關閉 SSH 或離開 tmux 後 Running 仍計費。[實例操作](https://docs.glows.ai/docs/my-instance)

快照保留 VM 磁碟上的檔案與環境，排除 DataDrive。平台未提供直接匯出快照，取件需重新建立實例。依本次查到的公告，快照按實際容量每 GB 每小時 0.0001 Credit，例如 30 GB 保留 30 天約 2.16 Credits，實際容量待確認。若下次需要離線取件，可在建機前確認 DataDrive 方案。已啟動 VM 無法直接新增掛載。[快照費率](https://docs.glows.ai/docs/snapshots) · [常見問題](https://docs.glows.ai/zh-TW/docs/faqs)

## 5. 後續轉到雲端的條件（已暫停）

1. **先確認模型可用。** 驗證末版的訓練設定、權重、前後處理器與正規化檔。以真實樣本離線推論，確認輸出每步 8 維且皆有限。評估用完整副本，因課程 `rollout.py` 載入時可能改寫 config.json。
2. **補傳評估檔案。** 原包只足夠訓練。V3 的 058630、V5 的 056170 各約 198 MiB，另需課程 simulator、scripts、eval、診斷工具、各模型 store 與物件位置規格。先核對 VM 的 Isaac Lab 版本與 LeIsaac，再決定是否補傳原始碼。初估共 425–490 MiB，未含額外環境下載。
3. **獨立驗證模擬。** 新 shell 使用預裝 Isaac Sim 5.1.0、Isaac Lab 2.3.2 作起點，核對 NumPy 1.26、LeRobot 推論、LeIsaac、PhysX GPU、Vulkan、雙相機與畫面存檔。原 `activate-sim.sh` 指向本機 `.venv-sim`，舊 P1 腳本含本機路徑與專用 seed，移植前需調整。[課程模擬安裝腳本](../physical-ai26-course-project/scripts/install_sim_host.sh) · [模擬版本清單](../physical-ai26-course-project/requirements-sim.txt)
4. **P3-C 通過後再決定 P4。** 先以 seed 42、h100、單環境、官方 20 秒進行 5 回合開發短測，核對 JSONL、診斷、停滯與下降偏移。P4 保留 seed 20261217，V3／V5／V7.8-C2 各 50 回合，在同一環境核對杯位、光照與指令後配對。開發結果另列。[實驗規格](../PROJECT_HANDOFF.md#act-train)

**交接界線**　雲端訓練與備份依本紀錄核對。本機評估見 [E56–E57](EXPERIMENT_LOG.md)。完整模型備份與三組 loss 疊圖仍待確認。

## 6. 舊版移轉執行計畫（已暫停）｜2026-12-19

**決策**　沿用已完成訓練的 RTX 6000 Ada VM。從雲端原件完成 P3-B 驗收，再分兩批移轉 P3-C 與 P4。保留本機末版下載作為獨立備份。先前的下載進度與本節的預估容量，都不能當作備份完成的證據。階段 A 已取得首輪檢查結果。階段 B 至 E 尚待雲端執行。

### A. 先用新的 SSH 視窗檢查 VM

**2026-12-19 21:23 台北，雲端畫面回報**　執行結果清單的 sha256sum 成功（本機同名清單 56 筆），磁碟可用 53 GiB。env_isaaclab 中 NumPy 1.26.0、torch 2.7.0+cu128、torchvision 0.22.0+cu128。isaacsim、leisaac、lerobot、simulator、torchcodec 未查得版本 metadata。SSH 的 DISPLAY 空白，有 Xorg、vulkaninfo、xwininfo，未找到 xwd。需再查實際模組路徑、可用 X 顯示及 Vulkan 裝置。

**補傳包 A 已在本機備妥**　[壓縮檔](../glows-p3c/p3-eval.tar.gz) 共 14,307,657 bytes，[130 檔清單](../glows-p3c/SHA256SUMS)已試解壓驗證。包含課程程式、資產、診斷、E54 store、LeIsaac 0.4.0 wheel 及[檢查腳本](../glows-p3c/check-vm.sh)。wheel 內 124 份 Python 原始碼與本機模擬環境吻合。解壓後在乾淨 env_isaaclab 執行 `bash ~/p3-eval/check-vm.sh`。僅查環境，不安裝或啟動模擬。

保留下載中的本機終端和訓練用 tmux。另開 SSH 登入同一台 VM，在只有 `env_isaaclab` 的新 shell 執行。這一段只讀取原件、環境與版本，沒有安裝與模擬步驟。若第一行出現目錄錯誤，先核對所在的實例。

```bash
(
  set -eo pipefail
  cd ~/p3-e54
  test -f cup_v78_c2_act.sha256
  test "$(wc -l < cup_v78_c2_act.sha256)" -eq 56
  sha256sum -c --quiet cup_v78_c2_act.sha256
  echo 'P3 files verified: 56/56'
  cd physical-ai26-course-project
  readlink outputs/train/cup_v78_c2_act/checkpoints/last
  df -h .
  nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv
  echo "Conda=${CONDA_DEFAULT_ENV:-unset} venv=${VIRTUAL_ENV:-unset} DISPLAY=${DISPLAY:-unset}"
  python -B - <<'PY'
import sys
from importlib import metadata, util

print(sys.executable)
for name in ("isaacsim", "isaaclab", "isaaclab_tasks", "leisaac", "lerobot",
             "simulator", "numpy", "torch", "torchvision", "torchcodec"):
    try:
        version = metadata.version(name)
    except metadata.PackageNotFoundError:
        version = "no metadata"
    spec = util.find_spec(name)
    print(name, version, spec.origin if spec else "not found")
PY
  for tool in vulkaninfo xwininfo xwd; do
    command -v "$tool" || echo "$tool unavailable"
  done
)
```

- 校驗失敗時保留錯誤與原件，先判斷是日誌變更、檔案缺漏或權重損壞。若 `last` 非 `056170`，直接核對編號目錄。套件缺少 metadata 時再查啟動後的實際來源，特別是由 Isaac Sim 注入的模組。
- 在訓練用 `.act` 另以新程序核對五份 checkpoint 的 training_step、優化器、RNG、正規化與前後處理器。從 `056170/pretrained_model` 副本載入，取 E54 真實影像與狀態，走完整前處理、推論與後處理，核對動作序列 100×8 及有限值。保留 V5 設定差異和 112 筆 loss，三組疊圖以更新步與名義遍數各畫一張。

### B. 分開訓練、模擬和統計環境

| 用途 | 位置建議 | 核對方式 |
|---|---|---|
| 訓練與權重重載 | 原 `~/p3-e54/physical-ai26-course-project/.act` | 保留已運作的路徑、NumPy 2.4.6 和 TorchCodec 0.5。訓練已結束。 |
| Isaac Sim 評估 | 新工作區 `~/p3-eval/physical-ai26-course-project`，獨立 tmux `p3-eval` | 從乾淨的預裝 `env_isaaclab` 檢查。保留 VM 的 Isaac Sim 路徑，排除 `.act`。先比對缺件，再決定是否以獨立 venv 共用預裝套件。 |
| 雲端 compare、統計及製圖 | 同一評估工作區的獨立 CPU 分析環境 | 先查 data-verification、PyArrow、rdflib、pyshacl、matplotlib 等。對 store 副本執行，檢查來源路徑及既有檔案。若來源無法核實，先取回 JSONL 用本機原始 store 核對。 |

本機已完成 P1-B 的 `.venv-sim` 實測版本為 Isaac Sim 5.1.0.0、isaaclab 0.54.3、isaaclab_tasks 0.11.14、LeIsaac 0.4.0、LeRobot 0.4.4、simulator 0.3.0、NumPy 1.26.0、torch 2.7.0+cu128、torchvision 0.22.0+cu128、TorchCodec 0.10.0+cu128。雲端本次查得 isaaclab 0.54.2、isaaclab_tasks 0.11.12。映像產品版本與 Python 套件版本分開登記。訓練端的 TorchCodec 版本與模擬端不同，優先檢查實際使用的推論路徑。

優先比對本機 IsaacLab 子模組 `4df6560e187f2cc66685b41b21b259f4485d0c22` 和課程指定的 LeIsaac `24d3bcd3f1e4585740fc79921782c41617237812`。若預裝版本有差異，先在開發階段核對 API、動作與觀測。必要時在獨立環境對齊課程來源。正式三組鎖定同一個可驗證的環境與版本。避免直接執行完整 `make install-sim`，它會初始化 Git 子模組、安裝整套鎖定依賴，精簡傳輸包缺少完整 Git 結構。

### C. 兩批補傳與目錄配置

保留 `~/p3-e54` 原件。新工作區中，`rollout-diag.py`、`cup_diag.py` 與課程專案目錄並列，從課程專案根目錄啟動。上傳前逐檔生成相對路徑與 SHA-256，雲端驗證後解開到新目錄。只複製推論用 pretrained_model 全目錄，逐次新建副本，因 rollout 可能改寫 config.json。

| 批次 | 來源與內容 | 時機 |
|---|---|---|
| A，約 27–30 MiB | `packages/simulator/`（保留 src 與 assets 相對位置）、`scripts/`、`eval/`、`requirements-sim.txt`、診斷與截圖工具、E54 store、`my_specs/object_pose.ttl`、data_verification 程式。核對廚房 USD、BlueCup、PinkCup 及材質。 | 先做 P3-C。候選權重直接從 VM 原件複製，ResNet 快取可沿用 `~/p3-e54/torch`。 |
| B，約 396 MiB | 本機 V3 `cup_v3_eval/checkpoints/058630/pretrained_model/`、V5 `cup_v5_eval/checkpoints/056170/pretrained_model/`，各自 store、必要的分析程式與基準紀錄。模型來源相對 `outputs/train/`。 | P3-C 後補傳。若需補 IsaacLab 來源，另估約 63 MiB。 |

本次核對的 SHA-256 如下。V7.8-C2 的值取自雲端回傳清單，本機實體末版已驗證相符。

| 檔案 | SHA-256 |
|---|---|
| scripts/rollout.py | `0179bb5a0c15afca50319fa4117fd15bd1ef864ec13d9b418b9561abe7fcbe41` |
| eval/cup_stacking_eval.py | `5e9afa822474f600885af7c8a79fa6d0b5988bf34450e8aca6e582d06f6b83cf` |
| V3 058630 model.safetensors | `7f265338478763aa9d129d4b48202800095c3eaa06efd34fd0f9e0c0406602ae` |
| V5 056170 model.safetensors | `963cbf4ed7aac8d41b65e1e55d026e3c4f2abea2aad071e7f85a60ffba943513` |
| V7.8-C2 056170 model.safetensors | `978355ca9bd0b578ab15d92ff8216e2016992820e5794126131b298dcb711e08` |

### D. P3-C 開發驗收

先確認 NVIDIA Vulkan、GPU PhysX、資產、front／wrist 兩路影像和截圖。SSH 的 DISPLAY 為空時，在 VM 的 VNC 桌面另查顯示與授權。若需無視窗模式，先確定相機和報告所需的操作畫面仍可保存。以 seed 42 進行 5 回合開發短測。下列為部署完成後的指令模板，需先啟用驗證過的模擬環境。每次保留獨立目錄，缺圖或診斷失敗先記錄。

```bash
(
  set -eo pipefail
  cd ~/p3-eval/physical-ai26-course-project
  src="$HOME/p3-e54/physical-ai26-course-project/outputs/train/cup_v78_c2_act/checkpoints/056170/pretrained_model"
  run="$PWD/outputs/v78_c2_dev/p3/056170"
  test -s "$src/model.safetensors"
  mkdir -p "$(dirname "$run")"
  mkdir "$run"
  cp -a "$src" "$run/pretrained_model"
  diff -qr "$src" "$run/pretrained_model"
  sha256sum scripts/rollout.py eval/cup_stacking_eval.py > "$run/evaluator.sha256"
  export TORCH_HOME="$HOME/p3-e54/torch"
  python ../rollout-diag.py --diag-out "$run/diag.jsonl" \
    --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
    --policy_checkpoint_path="$run/pretrained_model" --device=cuda --enable_cameras \
    --eval_rounds=5 --seed=42 --num_envs=1 --policy_action_horizon=100 \
    2>&1 | tee "$run/rollout.log"
)
```

另保存啟動命令、版本、截圖與日誌指向的 `outputs/rollout/<時間戳>.jsonl`。診斷掛接失敗時主程式仍可能繼續，需核對官方與診斷的 0–4 回合、終止狀態及對照場景。檢查提起後停滯、對準、下降及開爪。用候選 store 做 compare。0/5 仍保留並排查，不據此換 checkpoint。完成短測評閱後才決定是否進入 P4。

### E. P4 正式比較及交付

- 執行前再掃描本機和 VM 的歷史官方 JSONL，確認 seed 20261217 未用於開發。本次本機 `outputs/rollout` 搜尋未命中。官方評估檔內有 `configure_seed(42)`，rollout 另傳入命令列 seed，必須用官方紀錄中的兩杯位置、光照及指令核實配對。
- 建議依 V3 058630、V5 056170、V7.8-C2 056170 順序，各自獨立新程序，在同一台 VM、同一環境跑 50 回合。單環境、h100、關閉 TE、官方 20 秒，共 150 回合。按模型分目錄保存官方 JSONL、診斷、命令、版本、雜湊、日誌、成功與失敗畫面。逾時算失敗，中斷另列，保留全部分母。
- 主比較為 V5 對候選，V3 作歷史參考。各組報成功率與 Wilson 95% 區間，逐回合匹配後計算配對差與雙側精確 McNemar。逐模型對自己的 store 做 compare，列覆蓋內外、已見／未見格對與失敗階段。依[原規格](../PROJECT_HANDOFF.md#act-eval)判讀後再選 P5。
- 每模型結束即回傳官方 JSONL、摘要、日誌、診斷與雜湊，接著傳代表截圖及完整圖檔。先前本機 30 回合約 30 MiB 截圖、3.8 MiB 診斷。全量截圖仍可能拖慢下載。當地完整備份或快照驗收依第 4 節，Release 前確認保留範圍及可復原性。
- 本機 P1-B 的 V5 30 回合約 20 分 11 秒。若吞吐相近，150 回合約 101 分鐘、約 1.21 Credit，只含正式模擬。用 P3-C 實際時間重估，另計安裝、等待、回傳與儲存。若 VM 缺少可用渲染或無法對齊模擬環境，先保留雲端資料與診斷，把三組正式比較一起移回同一套本機環境。
