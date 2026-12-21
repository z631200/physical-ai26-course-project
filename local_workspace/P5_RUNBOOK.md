# P5 堆杯實驗交接與命令

**[P6 正式結果](./experiment_records/p6/eval-v150/README.md)｜2026-12-21 完成。個人模型採用 V5-150 `168510`。** 同一批 50 個場景（seed 20261230），V5 25/50、T15 34/50、V5-150 **45/50（90%）**。主要比較比 V5 高 40 個百分點，雙側精確 McNemar p = 0.000036，通過預設替換門檻。

沿用 V5 狀態機，原 50 集加上新增 100 集，共 135,258 幀。訓練至 169,075 步，依[事前計畫](./P6_EVAL_PLAN.md)只評估第 168,510 步的 V5-150。同更新數下比 T15 高 22 個百分點（探索性 p = 0.027）。主要比較同時增加示範與更新次數，無法單獨估計資料量的效果。

本手冊僅供重現 P5。P6 的訓練與評估見 [P6 執行紀錄](P6_PLAN.md)。

## 歷史紀錄（以下決策與待辦僅適用於當時輪次）

> **[C7 閉環交叉推論完成](experiment_records/p5/c7/README.md)，保留 V5 056170。** 20 對開發場景 V5／C1 提起 17／13、成功 11／13，與 C5 分列。同輸入換模型未見一致水平偏差。僅 V5 提起的場景中，C1 合爪附近杯位移中位約 32 mm，C5、C7 都觀察到。下一步優先離線追溯首次推杯時間，暫不改合爪或重訓。以下為歷史紀錄。

> **[C6 抓取診斷完成](experiment_records/p5/c6/README.md)，保留 V5 056170。** C5 提起 V5 35/50、C1 25/50。僅 V5 提起的 14 對中，C1 在合爪前 30 步全部離杯心更遠。C1 較早到達相同高度，沒有一致提前合爪的證據。若續做，先交叉回放第 200、300 步附近的閉環輸入。未重訓。以下為歷史紀錄。

> **[C5 正式評估完成](experiment_records/p5/c5/README.md)，保留 V5。** seed 20261223，50 對。V5 21/50、C1 20/50，差 −2 個百分點，p=1.000。C1 提起較少，前向失準後較常回正。以下保留歷史交接狀態。

> **[E71 C3 正式資料驗收通過](experiment_records/p5/c3/README.md)。** V5 原 40 集與正式回正 10 集共 45,400 幀，雙杯各 9/9 格，兩筆越界警告。C4 封包已在本機核對，尚未上傳或訓練。保留 V5 056170。

> **[E70 C2 離線驗收通過與 C3 命令](experiment_records/p5/c2/README.md)。** 40 集 V5 加 10 集試錄共 45,400 幀，僅供演練。此為歷史演練，正式集另見 E71。保留 V5 056170。

> **[E69 改良版 C1 試錄通過](p5c/C1.md)。** +25、+40 mm 各 5 集，10/10 回正且堆疊成功。下降前水平距離中位數 C1 7.78 mm、V5 3.65 mm。保留 V5 056170，未正式收集、訓練或評估 C1。下列舊輪次記錄各階段當時的決策。

> **[P5-T 續訓與正式評估完成（E66–E68）](experiment_records/p5/continuation/RESULTS.md)，保留 V5 056170。** T10 與 T15 開發輪同分，依規則選 T10。正式 50 對，V5 24/50、T10 26/50，差 +4 個百分點，雙側精確 McNemar p = 0.804，未達替換門檻。E68 後優先進行 C1 回正試錄。

> **[P5-W 訓練與正式評估完成（E64–E65）](experiment_records/p5/weighted/RESULTS.md)，保留 V5 056170。** 新 seed 20261224，50 組完全配對。官方成功 V5 18/50、Hybrid 14/50、加權 Hybrid 12/50。加權對原版差 −4 個百分點，雙側精確 McNemar p = 0.804。結束加權支線。B1、C1 未啟動。

> [E63 前輪紀錄](experiment_records/p5/A6.md)　[A5](experiment_records/p5/A5.md)正式評估完成：V5 20/50、Hybrid R1 14/50，配對 7／7／13／23，差 −12 個百分點，McNemar p = 0.263。A6 判定證據不足，保留 V5 056170。B1／C1 未啟動，由負責人決定。

先讀[研究決策](CUP_STACKING_PROPOSAL.md)、[作業核對](report/REQUIREMENTS.md)、[HF 比較](experiment_records/hf_20261220/README.md)。A3（E61）、A4（E62）、A5 與 A6（E63）已完成。

2026-12-20（台北）｜[A3 正式收集](experiment_records/p5/A3.md)已通過（E61），50/50 保存並與 V5 配對，48,781 幀。工作目錄為 `/home/cheng/桌面/phyai_team`。A4 雲端訓練已完成，A5 評估與 A6 分析已完成（E63）。每階段可交給不同 agent，依序執行，共用同一份工作區。由負責人選擇是否進入下一階段。

<a id="p5w-check"></a>
## P5-W 驗收完成

在工作區根目錄複核，不耗用模擬 GPU。

```bash
sha256sum -c --quiet experiment_records/p5/weighted/E65.sha256 &&
physical-ai26-course-project/.venv/bin/python -I offline-checks/p5w_check.py --stage w --seed 20261224 --verify
```

當次命令為 `bash run-p5w.sh --stage w --seed 20261224`。已封存，勿重跑。W 專用入口獨立於 A5，保留原版雜湊。E65 的 V5 在 16 次對準後失敗中有 13 次下降前失準。若選做 C1，使用 V5，沿用下方 C1 規格，另建獨立路徑並查重 seed。

## P5-T 已完成

使用 glows-p5t 的 run-t.sh，不使用 p5-agent.sh。工作區複核命令為 `sha256sum -c experiment_records/p5/continuation/verified.sha256` 及 `bash glows-p5t/test-package.sh`。續訓及模擬均已封存。以 [E68 驗收](experiment_records/p5/continuation/RESULTS.md) 的 --verify 命令重算，勿重跑已有情境。

## 如何派工

```bash
cd /home/cheng/桌面/phyai_team
bash p5-agent.sh
bash p5-agent.sh A3
sha256sum -c experiment_records/p5/A2R.sha256
```

第二行列出階段，第三行列出 A3 正式收集與驗收規格，第四行唯讀核對雜湊。前置驗收通過後，才以 `bash p5-agent.sh --start <代號>` 啟動指定任務。使用 `--start` 即要求該 agent 執行選定階段，A2、A3、A4、A5 會用到 GPU。每次只啟動一個階段。各段內的命令是交給執行者的操作規格，先確認前置條件，避免重複手動執行。

| 順序 | 交付 | 執行範圍 |
|---|---|---|
| A1 → A2 | 控制器與離線測試 → 10 集試錄 | 先驗證換段，再開 Isaac Sim |
| A3 → A4 | 50 集正式示範與驗證 → ACT 權重 | 資料配對通過才訓練 |
| A5 → A6 | 兩組各 50 回合 → 配對分析及報告 | 先完成評估程式自測，再用新 seed |
| B1 或 C1 | 擴量或回正 | A6 後擇一，獨立驗收 |

## 共用規則與交接

- 閱讀 [主交接 §3.5](PROJECT_HANDOFF.md#act-next)、[本機環境](LOCAL_EVAL_HANDOFF.md)、[實驗紀錄](experiment_records/EXPERIMENT_LOG.md)。實際來源在工作區根目錄，`physical-ai26-course-project/local_workspace` 是快照。所有 shell 區塊從工作區根目錄以新 Bash 執行。激活腳本會切到課程 repo，模擬與分析要分開。
- 每段開始前查 `experiment_records/p5/<代號>.md` 及前一段驗收。每段結束記錄 PASS／BLOCKED、日期、命令、環境、雜湊、來源與輸出路徑、實際分母、異常、處理結果和下一個可執行命令。附依據，更新實驗紀錄與兩份交接，實做後才接續最新 E 編號。舊檔保留，修訂以附記記錄。已完成的階段只複核。
- 執行模擬前說明本階段用途、視窗、估時及輸出位置，檢查 `nvidia-smi`、`df -h .`、DISPLAY 與是否有同用途程序。A4 改用 Glows.ai，模擬及評估仍用本機。原始碼變更限工作區工具，保留官方 `eval/cup_stacking_eval.py`、`scripts/rollout.py`、舊權重與結果。每段建新輸出，若衝突或中斷，先檢查可恢復內容，保留殘檔並記錄新版本路徑。正式評估不得刪掉失敗或補抽。
- 主比較為混合版對 V5 056170。P4 整體 17/50 對 18/50 是 V7.8-C2 對 V5。兩模型共同對準的 20 個情境中成功 13 對 6，只用於提出假設。示範控制器可讀杯位，ACT 推論只用 front、wrist 和 9 維 state，輸出 8 維 action。
- 預留評估 seed A5 用 20261221、B1 用 20261222、C1 用 20261223。三者在規劃時的官方及診斷 header 未見。執行前重新查全部紀錄，若衝突，在看結果前另訂並記錄未用 seed。P4 的 20261217 不再使用。每輪兩組用同一新 seed，獨立輸出。

## A1 控制器 agent｜實作與離線驗證

前置為 E57，僅做程式與離線測試。建立 `cup_sm_p5a.py`，在 `record-cups.py` 增加 `--sm p5a`，建立 `offline-checks/p5a_check.py`。已交付並通過 [E58](experiment_records/p5/A1.md)，以下保留驗收規格。資料讀取與影像驗證在 `offline-checks/p5a_dataset.py`。

- 以 `cup_sm_v5.py` 為母版，保留第 1–4、6–8 段、原夾爪等待與 V5 的 `--save-rule eval`。只把第 5 段（零起算 event 4）換成 `cup_sm_v7.py` 的 V7.8-C2 搬運和停穩邏輯。依 `run-p2-collect.sh` 的 V78 參數與 `diagnostics/cup_v78_c2_act_b505.jsonl` header 鎖定設定，核對減速 150、H=4、Ki 0.10、尾段 0.03、橫向回授、阻尼、防積分飽和及 C2。保留原控制器選項相容性。
- 只由一套時鐘推進。每步依序 pre_step、get_action、env.step、after_step、診斷、advance。核對搬運起始夾持偏移、最後參考位置傳給 V5 下降、夾爪持續閉合、換段時計數、跨集 reset。每集記錄設定、階段步數、C2 原因、觸頂、首尾參考、實際手及杯位、夾爪、光照、任務、保存判定。V7 嚴格篩選和 P2 的 3 mm 門檻只作診斷。
- 測試關閉混合邏輯可重現 V5、固定輸入下搬運與 V7.8-C2 一致、短距離、停穩連續三步、缺讀值、防護暫停、400 步上限、4→5→6、連續兩集重置及舊 CLI。參考 `offline-checks/v78_off_equivalence.py` 和 `offline-checks/p2_collect_compare.py`。測試不得啟動 Isaac Sim。另實作下列 trial 和 formal 驗收入口，核對 A2、A3 所列條件，異常時以非零碼退出。
- 交付後以下命令需通過，並記錄真實輸出。既有資料可用於演練讀取及失敗檢查，禁止填造試錄結果。

```bash
physical-ai26-course-project/.venv/bin/python -I offline-checks/p5a_check.py selftest
```

## A2 模擬 agent｜暫存試錄 10 集

**兩批均已執行，僅供複核。** [E60 修訂版](experiment_records/p5/A2R.md)已通過，10/10 保存、配對、通過 C2。新旗標為 `--p5a-tail-guard`，驗收用 `trial_r1`。以下為原批操作紀錄。 [E59 驗收](experiment_records/p5/A2.md)為 BLOCKED。10/10 保存與配對，第 4 集第 5 段達 400 步，未進入 C2。保留兩批原檔，勿原位重跑。

前置為 [A1 PASS](experiment_records/p5/A1.md)。確認本機保有 V5、V7.8-C2 b505 的原始資料集及診斷。以下同一段命令啟動一次本機 Isaac Sim，重用 V5 收集 seed 505 的前 10 組。估計 10–20 分鐘，實際依本機速度。暫存資料在獨立目錄，診斷及日誌持久保存。

```bash
set -eo pipefail
ws=$PWD
physical-ai26-course-project/.venv/bin/python -I offline-checks/p5a_check.py selftest
test ! -e experiment_records/p5/trial.json
test ! -e diagnostics/p5a_trial.jsonl
test ! -e p5a_trial.log
test ! -e experiment_records/p5/trial_root.txt
trial=$(mktemp -d /tmp/phyai-p5a.XXXXXXXX)
set -C
printf '%s\n' "$trial" > experiment_records/p5/trial_root.txt
source "$ws/activate-sim.sh"
HF_LEROBOT_HOME="$trial/lerobot" python -u "$ws/record-cups.py" auto --sm p5a \
  --save-rule eval --cup-range eval --light-range eval --seed 505 --count 10 \
  --name p5a_trial --views --diag "$ws/diagnostics/p5a_trial.jsonl" > "$ws/p5a_trial.log" 2>&1
cd "$ws"
physical-ai26-course-project/.venv/bin/python -I offline-checks/p5a_check.py trial
```

輸出 `experiment_records/p5/trial.json`。逐筆對照 V5 前 10 筆，列起點、光照、是否提起、搬運越過、下降前後水平誤差、夾爪、耗時、失敗與保存數。確認 10 筆完整、有正確配對、無非有限值、換段跳變、異常觸頂或超過 1,200 步。若任何一筆不符合 V5 保存規則，先診斷並判斷能否配對，再決定修訂。試錄不得併入 A3。驗收會按嘗試序號配對，分開比較重置座標與第 6 步後的首幀。保存不足、序列錯位或資料錯誤會回傳非零碼，先查診斷及現有報告，勿覆寫。

## A3 資料 agent｜正式收集與覆蓋驗證

前置為 [A2 R1 PASS（E60）](experiment_records/p5/A2R.md)。核對 `trial_r1.json` 與修訂版雜湊，使用 `--p5a-tail-guard` 從頭收集，約 50–75 分鐘。E60 暫存資料已不在目前工作區，依留存的診斷和驗收紀錄核對。正式位置必須全新。分列開發起點前 10 對與其餘 40 對的觸頂、步數、越過及下降前後誤差。保留 3 mm 超限診斷，不改 eval 保存規則。

```bash
set -eo pipefail
ws=$PWD
name=cup_p5a_hybrid_r1
sha256sum -c experiment_records/p5/A2R.sha256
physical-ai26-course-project/.venv/bin/python -I offline-checks/p5a_r1_check.py
test ! -e experiment_records/p5/formal_r1.json
test ! -e "diagnostics/$name.jsonl"
test ! -e "record-$name.log"
test ! -e "physical-ai26-course-project/datasets/local/$name"
source "$ws/activate-sim.sh"
test "$HF_LEROBOT_HOME" = "$PWD/datasets"
set -C
python -u "$ws/record-cups.py" auto --sm p5a --p5a-tail-guard --save-rule eval \
  --cup-range eval --light-range eval --seed 505 --count 50 --name "$name" \
  --views --diag "$ws/diagnostics/$name.jsonl" > "$ws/record-$name.log" 2>&1
cd "$ws"
physical-ai26-course-project/.venv/bin/python -I offline-checks/p5a_check.py formal_r1
```

核對 V5 的 50 對實際起點、光照與任務，分開記錄 reset 與保存首幀，逐筆比對同時點。保留拒存原因，若不足 50 個有效配對即停，提出共同補採及兩組重訓方案。驗收 `meta/info.json`、索引、時間戳、每集長度、雙鏡頭 640×480、60 Hz、9 維 state、8 維 action、統計與每集首中末影像。結果存 `experiment_records/p5/formal_r1.json`。通過後另開分析 Bash。

```bash
set -eo pipefail
source ./activate-act.sh
name=cup_p5a_hybrid_r1
test ! -e "stores/$name"
set -C
python scripts/store.py ingest --dataset "datasets/local/$name" --task HCIS-CupStacking-SingleArm-v0 > "../$name-ingest.log" 2>&1
python scripts/store.py verify --store "stores/$name" --spec my_specs/object_pose.ttl --format text > "../$name-verify.log" 2>&1
lerobot-dataset-viz --repo-id "local/$name" --root "datasets/local/$name" --episode-index 0 --num-workers 0
```

用檢視器查看重置與完成、兩個視角、state 曲線及動作，保存首末畫面和集號。另報雙杯界內數、格對出現一次及至少兩次的數量、不同起點與完整動作數、各階段幀占比。主規格為兩杯各 3×3 格、每格至少兩筆，確認 verify 判定並列越界、格對次數。V-AUG 選做，從 `specs/cup_stacking/image_augmentation.ttl` 複製新規格，事前固定強度 2500–8000、色溫 3000–6500 K、各三等分、每格至少兩筆，兩組同規格另存。V-AUG 另建獨立 store，重跑 verify 可能清除先前 compare。保留 VB-POSE 主結果、規格、圖及日誌。光照描述統計不得當成正式驗證。

## A4 訓練 agent｜Glows.ai ACT

**依使用者最新指定，採用 [Glows.ai A4 手冊](experiment_records/GLOWS_AI_P5A.md)。** 由操作者在 VM 啟動。下方本機訓練命令只作設定對照，勿重複啟動。回傳路徑為 `glows-results/p5a/physical-ai26-course-project/outputs/train/cup_p5a_hybrid_r1/checkpoints/056170/pretrained_model`。以該處做重載和雜湊驗收，A5 同樣使用這份末版。

名義遍數以 224,680 除以實際保存幀數。正式集 48,781 幀，約 4.61 遍（V5 為 5.00）。固定更新量下，試驗同時包含搬運時長與訓練抽樣權重的影響。

前置為 A3 PASS、50 集完整配對及 VB-POSE 通過。確認 V5 既有權重雜湊與 [本機交接](LOCAL_EVAL_HANDOFF.md) 一致。使用本機 `.venv`，先查 CUDA、LeRobot、TorchCodec、可用顯存與磁碟。預估約一小時。若使用相同 V5 訓練資料及設定，沿用 056170。

```bash
set -eo pipefail
source ./activate-act.sh
name=cup_p5a_hybrid_r1
out="outputs/train/$name"
test ! -e "$out"
test ! -e "../$name-train.log"
python -c 'import torch, torchcodec, importlib.metadata as md; print(torch.__version__, md.version("lerobot"), torch.cuda.get_device_name(0)); assert torch.cuda.is_available() and md.version("lerobot") == "0.4.4"'
set -C
PYTHONUNBUFFERED=1 lerobot-train --dataset.repo_id="local/$name" --dataset.root="datasets/local/$name" \
  --policy.type=act --policy.device=cuda --policy.chunk_size=100 --policy.n_action_steps=100 \
  --policy.optimizer_lr=1e-5 --policy.optimizer_lr_backbone=1e-5 --dataset.image_transforms.enable=false \
  --policy.push_to_hub=false --wandb.enable=false --seed=123 --batch_size=4 --num_workers=4 \
  --steps=56170 --save_freq=11234 --log_freq=500 --output_dir="$out" --job_name="$name" \
  > "../$name-train.log" 2>&1
grep 'End of training' "../$name-train.log"
for step in 011234 022468 033702 044936 056170; do
  test -s "$out/checkpoints/$step/pretrained_model/model.safetensors"
done
test "$out/checkpoints/last" -ef "$out/checkpoints/056170"
sha256sum "$out/checkpoints/056170/pretrained_model/"* > ../experiment_records/p5/weights.sha256
```

在另一個 Bash 從根目錄用 `tail -f cup_p5a_hybrid_r1-train.log` 看進度。驗收五份 checkpoint 及續訓狀態，檢查設定與 V5、正規化、最後記錄的 loss、實際遍數與耗時。末版前處理、推論、後處理重載後用第 0、25、49 集首幀確認輸出有限，整段形狀 (1,100,8)。記錄雜湊。若訓練中斷，核對完整 checkpoint 及 optimizer/RNG，依原設定續訓並另記日誌，勿重新開始覆寫。

## A5 評估 agent｜兩組正式配對

（E63 已完成，見 [A5](experiment_records/p5/A5.md)。`sim-shots.sh` 會拍入疊在模擬器上方的視窗，評估期間勿遮擋 Isaac Sim，事後用 `offline-checks/shots_overlap.py` 檢查。）前置為 A4 PASS。已建立 `run-p5.sh` 與 `offline-checks/p5_check.py`，以下命令為應交付的入口。重用 `run-p4.sh`、`offline-checks/p4_check.py` 與 P3-C 驗收函式，將模型名稱、來源、store、seed、輸出及配對欄位參數化。保留 P4 舊入口和結果。避免 P4 固定的三組名稱、輸出目錄及 V7.8-C2 專屬格對計算套用到混合版。

- A5 的兩組依序為 `v5`（`cup_v5_eval`）和 `hybrid`（`cup_p5a_hybrid_r1`），混合版來源依 A4 回傳路徑，V5 來源為課程 repo 的 `outputs/train/<名稱>/checkpoints/056170/pretrained_model`，各自對應 `stores/<名稱>`。輸出為 `outputs/p5/a/{v5,hybrid}/`。對照已登記的來源雜湊。每組建立獨立可寫副本，以 `sim-shots.sh` 截取模擬器程序視窗。
- `--selftest` 只讀 E57，使用暫存輸出，重現 V5 18、V7.8-C2 17、50 對、雙方成功 6、僅候選 11、僅基準 12、雙方失敗 21、p = 1.0。測缺回合、配對不一致與舊目錄拒寫。dry-run 列印實際指令、seed、雜湊、環境與輸出，禁止啟動模擬或寫正式資料。
- 使用 `rollout-diag.py` 包裝官方 rollout，`--task=eval/cup_stacking_eval.py --policy_type=lerobot-act --enable_cameras --device=cuda --num_envs=1 --eval_rounds=50 --policy_action_horizon=100 --episode_length_s=20`。TE 關閉，seed 由下列命令傳入。核對 `--policy_checkpoint_path` 指向工作副本及 `--diag-out` 指向本組。兩組依序執行，約 65–80 分鐘。
- 保存來源與工作副本雜湊、命令、官方時間戳檔與 official.jsonl、diag.jsonl、rollout.log、shots、compare。每組執行 `scripts/store.py compare`，使用自己的 store、原 VB-POSE、帶時間戳的官方檔及獨立 JSON。若另做 V-AUG，分項存檔。中斷時保留已完成組及部分紀錄，僅在確認同輪 seed 與版本後接續未開跑組。

```bash
set -eo pipefail
bash -n run-p5.sh
physical-ai26-course-project/.venv/bin/python -I offline-checks/p5_check.py --selftest
bash run-p5.sh --stage a --seed 20261221 --dry-run
```

自測及預檢都通過才執行以下命令。seed 若事先另訂，同步更新 A5、A6。

```bash
set -eo pipefail
set -C
bash run-p5.sh --stage a --seed 20261221 > p5-a-run.log 2>&1
```

每組應有 0–49 各一筆官方回合、50 筆完整診斷，正式和診斷成敗一致，無 attach failed，compare 產物可讀。確認兩組初始杯位、燈光與指令。記錄實際匹配數及例外。若缺資料，保留現場並先修復紀錄讀取。

## A6 分析 agent｜判讀及報告

前置為 A5 完成。（E63 已完成，實際輸出目錄為 `p5_check.py` 寫入的 `experiment_records/p5/analysis_a/`，見 [A6](experiment_records/p5/A6.md)。）使用 A5 交付的入口，唯讀分析兩組正式紀錄，結果寫入 `experiment_records/p5/a/` 下的 `episodes.csv`、`summary.json` 和圖。既有分析先驗收，重算另建版本。

```bash
set -eo pipefail
set -C
physical-ai26-course-project/.venv/bin/python -I offline-checks/p5_check.py --stage a --seed 20261221 > p5-a-check.log 2>&1
```

1. 以官方狀態計分，逾時為失敗。列各組成功數／分母、Wilson 95% 區間及是否達團隊目標 50%。主比較以匹配情境計算（僅混合成功 − 僅 V5 成功）／匹配數，附配對四格、未匹配原因及雙側精確 McNemar。正差且 p < 0.05 才支持改善。無不一致對列平手，無匹配則只報各組成績。
2. 報未提起、提起未對準、對準後失敗、成功四類。沿用 P1.5 的 D=5 mm 與 3／7 mm 敏感度，列下降前／中失準、回正、滑落、逾時、終止缺幀、覆蓋內外及已見／未見格對。空分母列 N/A。官方達標可早於鬆爪。
3. 更新兩份交接、實驗紀錄、`experiment_records/build_records.py` 登記與彙整、`report/report_draft.md`、`report/SOURCES.md`，同步對應快照。記錄採集比例、比較圖、loss、訓練預算、示範保存率、ACT 成績、限制與檔案版本。英文報告將 E57 與 P5 分表。若證據不足保留 V5。決策寫入 A6.md，指定保留的資料集、控制器版本及 checkpoint。
4. 若主要問題為抓取失敗，優先核對接近位置、合爪時機及等待。若 A5 也出現未見格對較差，先列兩側分母、誤差與失敗階段，再決定 B1。分母太小時保留不確定性。若失準後回正不足，選 C1。若已有足夠結論，可結束實驗。

## B1 資料量 agent｜選做 50 對 100 集

前置為 A6 明確選 B1。使用 A6 登記的控制器及保存規則，保留原 50 集，以新收集 seed 909（執行前查重）從原分布增錄 50 集。先檢查 `record-cups.py` 的 `--sm` 應為 v5 或 p5a。沿用 A3 命令，把 name 改為 `cup_p5b_extra`、seed 改為 909、count 50，V5 用 `--sm v5 --save-rule eval` 並移除 R1 旗標，R1 用 `--sm p5a --p5a-tail-guard --save-rule eval`。將 A3 綁定 formal_r1 的驗收換成 B1 專用檢查，核對新起點與舊集無重複，報新增格對、光照及不同動作數。若不足，先記錄拒存及預登記下一批，按嘗試順序取前 50 個新有效起點。參照 P2 整併工具另建 `cup_p5b_100`，核對去重、來源對照、影片邊界、索引及統計。不得直接執行綁定 P2 名稱的整併腳本。

套用 A3–A6 的驗收與命令，訓練 name 改為 `cup_p5b_100`，測試首、中、末集，固定 56,170 次更新，列兩組幀數與實際遍數。新增 stage b 的兩組來源、雜湊與 store，將 A5、A6 的 `--stage a --seed 20261221` 改成 `--stage b --seed 20261222`，日誌前綴改成 `p5-b-`。比較固定算力下的 50 與 100 集。完成後交付 B1.md 與獨立結果表。

## C1 回正示範｜C3 已完成，待 C4

[正式驗收](experiment_records/p5/c3/README.md) · [後續計畫](p5c/NEXT.md)。已按 seed 505 完成 +25、+40 mm 各 5 集。40 集直接取自原 V5。正式資料和同名 store 為 cup_p5c_recovery。E70 是歷史演練，勿重跑錄製或混入試錄。

交接前可在工作區核對正式資料及本機封包，以下命令不會啟動訓練。

```bash
sha256sum -c --quiet experiment_records/p5/c3/{E71,dataset}.sha256 &&
(cd glows-p5c && sha256sum -c p5c.tar.sha256)
```

C4 未啟動。計畫使用單獨的 smoke 和正式輸出，以 V5 相同設定訓練 ACT 56,170 步。C5 另建 stage c 並重查預留 seed 20261223。C6 以配對官方成功率為主，另報提起、越過、橫向誤差、回正後再失準、耗時與逾時。
