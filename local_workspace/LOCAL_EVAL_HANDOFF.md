# 本機疊杯評估交接｜P6 正式驗收完成

> **2026-12-22 公開資源與團隊分支整理完成。** 未跑新的模擬、訓練或評估。
>
> - **Hugging Face（公開，已逐檔核對雜湊並確認免登入可下載）**：資料集 [`edu631200/cup_v5_p6_150`](https://huggingface.co/datasets/edu631200/cup_v5_p6_150) revision `647d6b9d9b7ddd69b2efff692d7b504a0502a9d4`；權重 [`edu631200/act_cup_v5_p6_150`](https://huggingface.co/edu631200/act_cup_v5_p6_150)（V5-150 第 168,510 步）revision `efb6f0cda083ca2a2715396dad7b0e49781dd83a`。repo 名稱與本機一致，未改名。
> - **上傳注意**：本機 `hf upload` 走 Xet 時，大影片傳到約一半會停住。改用 `HF_HUB_DISABLE_XET=1 hf upload-large-folder … --repo-type dataset --num-workers 4` 才傳完。該指令會在資料夾內建 `.cache/huggingface/`，傳完已刪除。
> - **團隊分支 `b_M144020014`（`MegaChenTW/PHYAI-final`，已推送至 `f395ba0`）**：根目錄只新增 `README_M144020014.md`，其餘全在 `M144020014/`。新增 `scripts/`（錄製、P6 合併、訓練、評估與驗收腳本，保留工作區子資料夾結構）、`results/p6/`（verify store、訓練 log、三組 official.jsonl 與 compare，絕對路徑已改為工作區相對路徑）、HF 連結與完整重現步驟。刪除 `figures/` 中與 `report/contribution/figures/` 重複的 6 張圖，報告改指向後者。`report/` 目錄與檔名不變。`6e68977`、`f395ba0` 移除所有指向個人 fork 的連結、「personal」用語、`z631200` 帳號名，以及程式註解和報告中對交接文件的引用。**團隊分支不得寫入個人專案的任何資訊**；只存在個人 fork 的紀錄僅保留文字、不附連結。HF 連結保留。
> - **交件前待辦（2026-12-22 23:59）**：團隊 repo 仍為 private，需由 MegaChenTW 改為公開；團隊最佳 checkpoint 與 Work Distribution（姓名、職責、比例合計 100%）待組內決定；英文 PDF（≤15 頁）、簡報與 `<group-id>_cp.zip` 尚未產出。

**跨組補充實驗（seed 42）**。V5-150 第 168,510 步成功 39/50（78%），tera0406 的 widepos 為 47/50（94%），widepos-aug 為 49/50（98%）。兩組各 50/50 場的杯位、燈光及指令逐場一致。以 V5-150 減對手計算，差值依序為 −16、−20 個百分點，雙側精確 McNemar p 為 0.0215、0.0063，兩項 Bonferroni 校正後為 0.0430、0.0127。此為單一 seed 的跨機探索比較。P6 正式選模依 seed 20261230 的 V5-150 45/50 對 V5 25/50，採用 V5-150。 [逐場對照](experiment_records/p6/seed42-tera/episodes.csv)

**[P6 正式結果](./experiment_records/p6/eval-v150/README.md)｜2026-12-21 完成。個人模型採用 V5-150 `168510`。** 同一批 50 個場景（seed 20261230），V5 25/50、T15 34/50、V5-150 **45/50（90%）**。主要比較比 V5 高 40 個百分點，雙側精確 McNemar p = 0.000036，通過預設替換門檻。

沿用 V5 狀態機，原 50 集加上新增 100 集，共 135,258 幀。訓練至 169,075 步，依[事前計畫](./P6_EVAL_PLAN.md)只評估第 168,510 步的 V5-150。同更新數下比 T15 高 22 個百分點（探索性 p = 0.027）。主要比較同時增加示範與更新次數，無法單獨估計資料量的效果。

三組皆使用 RTX 5070 Ti、h100、TE 關、單環境、每集 20 秒。從工作區執行 `physical-ai26-course-project/.venv/bin/python offline-checks/p6_eval_check.py three --verify` 可重驗 150 筆紀錄。無須再跑正式輪。

## 歷史紀錄（以下決策與待辦僅適用於當時輪次）

> **[C7 閉環交叉推論完成](experiment_records/p5/c7/README.md)，保留 V5 056170。** 20 對開發場景 V5／C1 提起 17／13、成功 11／13，與 C5 分列。同輸入換模型未見一致水平偏差。僅 V5 提起的場景中，C1 合爪附近杯位移中位約 32 mm，C5、C7 都觀察到。下一步優先離線追溯首次推杯時間，暫不改合爪或重訓。以下為歷史紀錄。

> **[C6 抓取診斷完成](experiment_records/p5/c6/README.md)，保留 V5 056170。** C5 提起 V5 35/50、C1 25/50。僅 V5 提起的 14 對中，C1 在合爪前 30 步全部離杯心更遠。C1 較早到達相同高度，沒有一致提前合爪的證據。若續做，先交叉回放第 200、300 步附近的閉環輸入。未重訓。以下為歷史紀錄。

> **[C5 正式評估完成](experiment_records/p5/c5/README.md)，保留 V5。** seed 20261223，50 對。V5 21/50、C1 20/50，差 −2 個百分點，p=1.000。C1 提起較少，前向失準後較常回正。以下保留歷史交接狀態。

> **[E71 C3 正式資料驗收通過](experiment_records/p5/c3/README.md)。** V5 原 40 集與正式回正 10 集共 45,400 幀，雙杯各 9/9 格，兩筆越界警告。C4 封包已在本機核對，尚未上傳或訓練。保留 V5 056170。

> **[E70 C2 離線驗收通過與 C3 命令](experiment_records/p5/c2/README.md)。** 40 集 V5 加 10 集試錄共 45,400 幀，僅供演練。此為歷史演練，正式集另見 E71。保留 V5 056170。

> **[E69 改良版 C1 試錄通過](p5c/C1.md)。** +25、+40 mm 各 5 集，10/10 回正且堆疊成功。下降前水平距離中位數 C1 7.78 mm、V5 3.65 mm。保留 V5 056170，未正式收集、訓練或評估 C1。下列舊輪次記錄各階段當時的決策。

> **[P5-T 續訓與正式評估完成（E66–E68）](experiment_records/p5/continuation/RESULTS.md)，保留 V5 056170。** T10 與 T15 開發輪同分，依規則選 T10。正式 50 對，V5 24/50、T10 26/50，差 +4 個百分點，雙側精確 McNemar p = 0.804，未達替換門檻。E68 後優先進行 C1 回正試錄。

> **[P5-W 訓練與正式評估完成（E64–E65）](experiment_records/p5/weighted/RESULTS.md)，保留 V5 056170。** 新 seed 20261224，50 組完全配對。官方成功 V5 18/50、Hybrid 14/50、加權 Hybrid 12/50。加權對原版差 −4 個百分點，雙側精確 McNemar p = 0.804。結束加權支線。B1、C1 未啟動。

> [E63 前輪紀錄](experiment_records/p5/A6.md)　A5 正式配對評估完成（seed 20261221）：V5 20/50、Hybrid R1 14/50，配對 7／7／13／23，差 −12 個百分點，McNemar p = 0.263，證據不足，保留 V5 056170。A6 分析已完成，B1／C1 未啟動。

[現行研究規劃](CUP_STACKING_PROPOSAL.md) · [作業核對](report/REQUIREMENTS.md) · [HF 逐版比較](experiment_records/hf_20261220/README.md) · [P5 執行手冊](P5_RUNBOOK.md)

**工作區複核**　E60 的暫存目錄目前不存在，保留了診斷、雜湊與原驗收結果。正式集 `cup_p5a_hybrid_r1`（E61）另建於 `physical-ai26-course-project/datasets/local/`，未併入試錄。

2026-12-20（台北）｜工作區 `/home/cheng/桌面/phyai_team`｜接手時先讀這一頁。若舊文件與本頁衝突，以本頁的執行位置與模型來源為準。

**目前進度**　P3-C、P4 已完成，官方結果及診斷均已驗收。§2–4 保留來源與歷史操作紀錄。[P5-A](#p5-local) A1–A6 已完成：A3 正式收集（E61）、A4 雲端訓練（E62）、A5 本機正式評估與 A6 分析（E63）。V5 20/50、Hybrid R1 14/50，證據不足，保留 V5。

### E68 本機複核

開發 80 集與正式 100 集分開保存在 `outputs/p5/t-dev/`、`outputs/p5/t-formal/`。各輪權重、指令、位置、光照及合圖均已驗收。[重算命令](experiment_records/p5/continuation/RESULTS.md)只讀舊紀錄。

### E65 本機複核

`outputs/p5/w/{v5,hybrid,weighted}/` 為獨立工作副本。使用 `rollout-p5w.py` 從相機觀測保存 1,657 張合圖。A5 的視窗截圖限制仍適用於舊資料。完整驗收命令見 [P5 手冊](P5_RUNBOOK.md#p5w-check)。

## 1. 進度與待辦

| 狀態 | 工作 | 完成條件 |
|---|---|---|
| 已完成 | P3-A 資料 | E54 選用 50 集、47,133 幀、60 Hz。80 次專家示範成功不能當成 ACT 成績。 |
| 已完成 | P3-B 訓練與末版驗收 | RTX 6000 Ada，seed 123，batch 4，lr 1e-5，56,170 步，35 分 36 秒。末次記錄 loss 0.044 在第 56,000 步。末版 7 檔共 206,754,333 bytes，連同日誌共 8 項通過 SHA-256。CPU 離線用第 0、36、49 集首幀推論，輸出皆為有限的 (1,100,8)。 |
| 已完成 | P3-C 本機短測（E56） | 2026-12-19 21:37–21:41 執行 `bash run-p3c.sh`。V7.8-C2 056170 為 1/5，提起 4/5，對準 3/5；同起點 V5 為 1/5，成功回合不同。紀錄驗收全部通過，覆蓋內 5/5。結果見 [PROJECT_HANDOFF §3.3.4](PROJECT_HANDOFF.md#p3c-result)、`experiment_records/p3c/`。 |
| 已完成 | P3-B 報告 | [三組曲線](experiment_records/figures/p4_loss.png)與[逐點 JSON](experiment_records/figures/p4_loss.json)，117／112／112 筆。V5 約 5 遍、V7.8-C2 約 4.77 遍，硬體不同。 |
| 已完成 | P4 正式評估（E57） | 2026-12-19 22:18 至 12-20 00:00，`bash run-p4.sh`。V3 8/50、V5 18/50、V7.8-C2 17/50；V7.8-C2 對 V5 配對差 −2 個百分點，McNemar p = 1.0，證據不足。驗收全部通過，截圖三組都只抓到 Isaac Sim。見 [PROJECT_HANDOFF §3.4.1](PROJECT_HANDOFF.md#p4-result)、`experiment_records/p4/`。 |
| 已完成 | P5-A1（E58） | [控制器與測試](experiment_records/p5/A1.md)通過。V5 只替換第 5 段，未啟動模擬。 |
| 驗收未通過 | [P5-A2（E59）](experiment_records/p5/A2.md) | seed 505 已保存並配對 10/10，僅 9/10 正常通過 C2。修正見 E60。[完整實驗計畫](PROJECT_HANDOFF.md#act-next) |
| 已通過 | [P5-A2 修訂版（E60）](experiment_records/p5/A2R.md) | 10/10 成功保存、配對與 C2，10,194 幀。第 4 集第 361 步正常換段。 |
| 已通過 | [P5-A3 正式收集（E61）](experiment_records/p5/A3.md) | 12-20 12:20–13:18。50/50 提起、成功、保存並與 V5 配對，0 次觸頂，48,781 幀。兩鏡頭完整解碼，VB-POSE 9/9＋9/9，store `stores/cup_p5a_hybrid_r1`。 |
| 已完成 | P5-A4 | 雲端訓練完成，末版及日誌已驗，完整備份已驗收。 |
| 已完成 | [P5-T](experiment_records/p5/continuation/RESULTS.md) | E66–68 完成。V5 與 T10 正式 50 對，全數在覆蓋內 |
| 已完成 | [P5-W](experiment_records/p5/weighted/RESULTS.md) | E64 雲端訓練、E65 本機三組 150 集，逐集重算 PASS |
| 已完成 | [P5-A5 正式評估（E63）](experiment_records/p5/A5.md) | 2026-12-20 14:35–15:41，`bash run-p5.sh --stage a --seed 20261221`。V5 20/50、Hybrid R1 14/50，兩組 50/50 配對、全在覆蓋內，驗收全部通過。V5 截圖 441/485 混入其他視窗，保留但不得公開。輸出 `physical-ai26-course-project/outputs/p5/a/{v5,hybrid}/`。 |
| 已完成 | [P5-A6 分析](experiment_records/p5/A6.md) | 配對 7／7／13／23，差 −12 個百分點，McNemar p = 0.263，證據不足，保留 V5。Hybrid 未提起 22（V5 12）。結果在 `experiment_records/p5/analysis_a/`。 |
| C3 完成 | [P5-C1](experiment_records/p5/c3/README.md) | 保留 V5 056170。正式資料已驗收，待 C4 訓練，尚無 C1 策略可評估。B1 暫緩。 |

## 2. 本機來源與環境

- 末版原件（本機 `glows-results/p3/physical-ai26-course-project/outputs/train/cup_v78_c2_act/checkpoints/056170/pretrained_model/`）和雜湊清單（本機 `glows-results/p3/cup_v78_c2_act.sha256`）只讀。課程 repo 為 physical-ai26-course-project（本機 `physical-ai26-course-project/`）。不要用 local_workspace 鏡像或截斷的 011234。
- 本機 RTX 5070 Ti，驅動 580.196.07，盤點時可用 14,200 MiB、磁碟 707 GiB。啟動時重查。用本機桌面登入的 Bash，沿用實際 DISPLAY，勿照抄 VM 的 :0。模擬用 activate-sim.sh（.venv-sim），資料分析另開 Bash 用 activate-act.sh（.venv）。兩者均切到課程 repo。不要混用 .act、.sim 或執行 uv sync。
- [Glows.ai 紀錄](experiment_records/GLOWS_AI_P3.md) §4 留給備份。雲端完整清單 56 筆，本機未完整備份早期權重及續訓狀態，不影響末版推論。最後畫面 Running，快照與釋放未確認。請使用者核對是否仍在計費，未經同意不要操作 VM、付費快照或 Release。

### 先做唯讀檢查

以下在本機新 Bash 依序執行。若任何一項失敗就停下查原因。沙箱內 nvidia-smi 失敗時先在本機桌面終端複查。

```bash
cd ~/桌面/phyai_team
(
  set -eo pipefail
  cd glows-results/p3
  list=$(grep -E '056170/pretrained_model/|cup_v78_c2_act-train\.log$' cup_v78_c2_act.sha256)
  test "$(printf '%s\n' "$list" | wc -l)" -eq 8
  printf '%s\n' "$list" | sha256sum -c -
)
source ./activate-sim.sh
which python
nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv
xwininfo -root >/dev/null && command -v xwd
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'
sha256sum scripts/rollout.py eval/cup_stacking_eval.py
```

本次核對的 SHA-256 如下。若變動，先釐清版本與可比性。

```text
0179bb5a0c15afca50319fa4117fd15bd1ef864ec13d9b418b9561abe7fcbe41  scripts/rollout.py
5e9afa822474f600885af7c8a79fa6d0b5988bf34450e8aca6e582d06f6b83cf  eval/cup_stacking_eval.py
7f265338478763aa9d129d4b48202800095c3eaa06efd34fd0f9e0c0406602ae  V3 058630 model.safetensors
963cbf4ed7aac8d41b65e1e55d026e3c4f2abea2aad071e7f85a60ffba943513  V5 056170 model.safetensors
978355ca9bd0b578ab15d92ff8216e2016992820e5794126131b298dcb711e08  V7.8-C2 056170 model.safetensors
```

## 3. P3-C 執行與驗收（E56 已完成）

啟動前告知使用者目的、視窗、耗時與輸出，確認本輪模擬已獲授權。下段接續上面的模擬 Bash。官方 rollout 可能改寫 config.json，每次都建立獨立副本。先準備視窗截圖，可參考 [run-p1b.sh](run-p1b.sh) 的 shoot 函式，勿直接跑該 V5 腳本。下段只負責推論與記錄，截圖需另行擷取。

```bash
(
  set -eo pipefail
  test "$VIRTUAL_ENV" = "$PWD/.venv-sim"
  src="$PWD/../glows-results/p3/physical-ai26-course-project/outputs/train/cup_v78_c2_act/checkpoints/056170/pretrained_model"
  run="$PWD/outputs/v78_c2_dev/p3/056170"
  test -s "$src/model.safetensors"
  mkdir -p "$(dirname "$run")"
  mkdir "$run"
  mkdir "$run/shots"
  sha256sum "$src"/* > "$run/source_sha256.txt"
  cp -a "$src" "$run/pretrained_model"
  diff -qr "$src" "$run/pretrained_model"
  sha256sum scripts/rollout.py eval/cup_stacking_eval.py ../rollout-diag.py ../cup_diag.py > "$run/evaluator_sha256.txt"
  cmd=(python -u ../rollout-diag.py --diag-out "$run/diag.jsonl"
    --task=eval/cup_stacking_eval.py --policy_type=lerobot-act
    --policy_checkpoint_path="$run/pretrained_model" --device=cuda
    --enable_cameras --eval_rounds=5 --seed=42 --num_envs=1 --policy_action_horizon=100)
  printf '%q ' "${cmd[@]}" > "$run/command.txt"
  "${cmd[@]}" 2>&1 | tee "$run/rollout.log"
  official=$(sed -n 's/^.*\[rollout\] per-episode log: //p' "$run/rollout.log")
  test -s "$official"
  cp "$official" "$run/official.jsonl"
  test -s "$run/diag.jsonl"
  sha256sum -c "$run/source_sha256.txt"
  sha256sum "$run"/pretrained_model/* > "$run/after_sha256.txt"
)
```

- [x] 已有輸出就先盤點，禁止覆蓋。中斷時保留殘檔並記錄原因。若自動取路徑失敗，按 rollout.log 指定的 outputs/rollout/*.jsonl 核對 header 與 checkpoint 後補存，勿直接重跑。
- [x] 確認 h100、TE 關閉、20 秒、單環境。官方 JSONL 一筆 header、回合 0–4 各一次。逐筆核對診斷與官方狀態，查找 `[diag] attach failed`。歸檔版本、指令、截圖、日誌與雜湊。
- [x] 對照 V5 同 seed 五回合（本機 `physical-ai26-course-project/outputs/rollout/20261219-150547.jsonl`），同編號的兩杯初始座標、光照、指令均一致才配對。按 [P1.5 定義](PROJECT_HANDOFF.md#act-drift) 記提起、對準 A、失準 X、回正 B、下降 D、入帶 Z、開爪 R、A→D、停滯及終止缺幀。D 用 5 mm，另列 3／7 mm。
- [x] 另開 Bash 做覆蓋比較，保存 stdout。即使 0/5 也如實報告，檢查正規化、動作與載入，不能補抽、換權重或改 horizon。若記錄錯位或介面異常，先排除再評估。短測不併入 P4。

```bash
cd ~/桌面/phyai_team
source ./activate-act.sh
run="$PWD/outputs/v78_c2_dev/p3/056170"
( set -eCo pipefail
  python scripts/store.py compare --no-save --store stores/cup_v78_c2_act \
    --spec my_specs/object_pose.ttl --rollout-log "$run/official.jsonl" > "$run/coverage.txt"
  cat "$run/coverage.txt"
)
```

## 4. P4 鎖定規格與交付（E57 已完成）

**P4 開跑前檢查紀錄（12/19 22:16）**　`bash run-p4.sh [--dry-run] [v3|v5|v78 ...]` 依序跑 V3 058630、V5 056170、V7.8-C2 056170，seed 20261217、各 50 回合、h100、單環境、20 秒，輸出 `outputs/p4/<v3|v5|v78>/`。開跑前檢查評估程式雜湊、DISPLAY、三份權重雜湊、輸出目錄不存在，以及 seed 20261217 只出現在 P4 自己已歸檔的官方紀錄。每組用可寫工作副本與 `sim-shots.sh` 截圖，150 秒後回報截圖是否抓到模擬器；跑完核對原件雜湊、官方紀錄恰為 0–49，再以帶時間戳的官方檔對自己的 store 做 compare（圖與 TTL 檔名不與既有檔重複，複製到 `compare/`）。任一步失敗即停，保留輸出，不重跑。分析 `offline-checks/p4_check.py` → `experiment_records/p4/`：逐組成功率與 Wilson 區間、P1.5 事件、覆蓋內外與見過／未見格對、V5 對 V7.8-C2 配對四格、差值與精確 McNemar（V3 只作參考）。dry-run 通過；`--selftest` 以 P3-C 與 P1 首輪資料重現 E56 數字（輸出在 `experiment_records/p4_selftest/`，不是 P4 結果），McNemar 對照 P1-B 3 對 7 得 p = 0.344。seed 20261217 經核對未被任何官方或診斷紀錄使用。

- [x] 開跑前已核對 seed 20261217。該 seed 已用於 P4，P5 另選。
- [x] 依序跑 V3（參考）、V5（基準）、V7.8-C2（候選）。前兩組取課程 repo 的 outputs/train/cup_v3_eval/checkpoints/058630/pretrained_model 和 outputs/train/cup_v5_eval/checkpoints/056170/pretrained_model，候選取上列原件。每組獨立新副本與輸出目錄，沿用短測固定條件，改為正式 seed、各 50 回合。核對 0–49，保存成功與失敗畫面。各自對應同名 store。
- [x] 只以官方 JSONL 計分。X、Y 差各 ≤20 mm 且藍杯高出 80–100 mm 須同一步成立。逾時算失敗，中斷另列。不能宣稱鬆爪後穩定。列各組成功數、分母與 Wilson 95% 區間、覆蓋內外及已見／未見格對，零分母標 N/A。
- [x] 主比較只用 V5 與候選匹配回合，列配對四格、差值（僅候選成功數減僅 V5 成功數，再除以匹配數）、雙側精確 McNemar 檢定。列未匹配原因。差為正且 p < 0.05 才報支持改善。完整規則見 [§3.4](PROJECT_HANDOFF.md#act-eval)。
- [x] 每輪交接寫明已完成項、輸出路徑、實際回合數、異常與下一步。依 [實驗紀錄](experiment_records/EXPERIMENT_LOG.md) 現有順序編號，更新 PROJECT_HANDOFF.md、報告草稿及來源。保留原始資料，不上傳。

**P3-C 驗收紀錄（E56）**　§3 四項都已完成：輸出未覆蓋；h100、TE 關閉、20 秒、單環境；官方 0–4 與診斷一致，無 attach failed；V5 配對 5/5；P1.5 事件與 3／5／7 mm 已計算；覆蓋比較存於 `coverage.txt`。截圖腳本以視窗標題比對，第一張誤抓使用者瀏覽器（含帳號資訊），已移到 `excluded_shots/`。已改用 `sim-shots.sh`：只截 `_NET_WM_PID` 屬於本次模擬器程序樹的視窗，判定記在 `.capture.log`。舊腳本的 `shoot()` 勿再沿用。

<a id="p5-local"></a>

## 5. P5-A 接手清單（A6 完成）

依 [E63](experiment_records/p5/A6.md)複核。A5 用 `sha256sum -c experiment_records/p5/A5.sha256`，A6 用 `experiment_records/p5/A6.sha256`。

- [x] 先讀 [P4 結果](PROJECT_HANDOFF.md#p4-result)與 [P5 規格](PROJECT_HANDOFF.md#act-next)。V5 第 1–4、6–8 段沿用原設定，第 5 段換成 V7.8-C2。檢查重置與兩個換段點。
- [x] 已試錄 10 集並與 V5 配對，全部成功保存。
- [x] 修正第 4 集觸頂。防護暫停由 199 降至 152 步，10 集重驗通過。
- [x] [A3 正式收集](experiment_records/p5/A3.md)：`cup_p5a_hybrid_r1` 50/50，`formal_r1` PASS。
- [x] VB-POSE 驗證通過，V-AUG 選做未做。
- [x] ACT 固定 56,170 步，seed 123、batch 4、lr 1e-5（E62）。seed 20261221 未使用，兩組各 50 回合，h100、TE 關、單環境、20 秒（E63）。截圖用 `sim-shots.sh`，但被其他視窗遮擋時仍會拍入，評估時勿讓其他視窗疊在 Isaac Sim 上。
- [x] 記錄配對成績、覆蓋、失敗階段、雜湊及輸出路徑（[A5](experiment_records/p5/A5.md)、[A6](experiment_records/p5/A6.md)）。
- [ ] 決定是否啟動 P5-B 擴量或 P5-C 回正，或結束實驗。
