# 公開堆杯訓練資料與本組比較｜2026-12-20

**維持 A3 的 50 對設計。** V5 已涵蓋 34 種雙杯起點格對，接近這批公開 50 集版本中最高的 37 種。P4 的失敗大量出現在已對準之後。先驗證搬運末端能否改善 ACT，保留後續獨立擴量試驗。這批資料僅用於研究設計，未併入訓練或用來估計他組分數。

## 三個影響決策的觀察

1. **相同集數可有不同分布。** kantipTH 的 baseline 和 broader 同為 50 集，格對由 8 增至 37，但後者單杯最稀格各只有一筆。V5 最稀格各兩筆，34 格對中有 13 種至少兩筆。V7.8-C2 為 32 和 12，兩者都還有未涵蓋組合。
2. **新增樣本和重複加權要分開。** leolin65 的 r3r4 有 386 條不同動作，b2-balanced 有 500 集，完整動作去重後仍為相同的 386 條，格對同為 63，重複採樣的格對由 52 增至 58。25 版中有 8 對版本共享完整動作，含跨帳號。無法據此認定影片相同、資料來源或採集意圖。
3. **每集長度影響訓練預算。** 19/25 個版本的中位長度為 595 幀。V5 為 891，V7.8-C2 為 937。第 236 幀合爪、第 516 幀重開的常見節奏與 V5 的 382.5、785 明顯不同。只比較命令時序，不能推斷接觸、抓穩或策略優劣。A4 固定更新數，另列名義遍數與各階段占比。

## 抽樣及口徑

作業 PDF 第 23 頁指向 [Hugging Face](https://huggingface.co/) 及 [LeRobot 檢視器](https://huggingface.co/spaces/lerobot/visualize_dataset)，未附班級清單。以 cup_stacking、cup-stacking、cupstacking、physical-ai26、physicalai26、taica、HCIS、stack_cup、physical-ai-cup、phyai 搜尋公開資料集，依名稱與 2026-11 起更新的候選篩選。這是便利樣本，帳號與版本皆不能換算成組數。

[候選清單](inventory.json)含 87 版，4 版未取得根目錄中繼資料，1 版 30 Hz 且缺杯位。其餘 82 版來自 25 個帳號，均標示 Franka Panda、LeRobot v3、60 Hz、雙 RGB 480×640、state 9、action 8、雙杯位置與燈光。每版一票，集數中位 73.5，範圍 1–1,185，31 版 ≤50 集、34 版 ≥100 集。含小樣本和多輪合併，無法當成正式訓練量建議。

從中選取等量、不同迭代、擴量、回正與重加權的 16 帳號 25 版。逐檔核對固定 revision 的 32 份 Parquet 大小和 LFS SHA-256，合計 5,372 集、3,484,929 幀，含重複。檢查幀序、集數、總幀數及數值，未檢視他組影片或重跑模型。表內連結均固定版本。

- 使用第一個保存幀，依本組 object_pose.ttl 分別將藍杯 x 8.80–9.00、粉杯 x 9.00–9.20、兩杯 y 6.38–6.58 m 各切三等份。單杯最少數各自計算，格對只計雙杯同時在界內，順序固定藍、粉，共 81 種。以課程 lattice_index 計算，右端點含入末格。
- 光照欄為強度 2500–8000、色溫 3000–6500 K 各三等份，至少兩筆的格數。此為額外描述，未執行正式 V-AUG。V7.8-C2 有一格僅一筆。官方主軸仍為單杯位置。不可將雙杯越界集數直接當成 verify 失敗。
- 不同動作按每集完整 float32 八維序列雜湊。另計四個起點座標四捨五入至毫米後的不同組合。合爪與重開用首個負值及之後首個正值，從第 1 個保存幀算起。[明細](comparison.json)另存五數摘要、格數、重疊與末幀幾何，末幀幾何無法代替官方首次達標。

| 版本 | 集數 | 不同動作 | 雙杯界內 | 格對／至少兩次 | 單杯最少 藍／粉 | 光照達標格 | 中位幀數 | 合爪／重開中位幀 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **cup_a** | 40 | 40 | 38 | 4 / 4 | 0 / 0 | 1 | 595 | 236 / 516 |
| **cup_v3_eval** | 50 | 50 | 48 | 34 / 13 | 2 / 2 | 9 | 936.5 | 361 / 827.5 |
| **cup_v5_eval** | 50 | 50 | 48 | 34 / 13 | 2 / 2 | 9 | 891 | 382.5 / 785 |
| **cup_v78_c2_act** | 50 | 50 | 48 | 32 / 12 | 3 / 2 | 8 | 937 | 393 / 851 |
| [physicalai26-123/cup_stacking_v2](https://huggingface.co/datasets/physicalai26-123/cup_stacking_v2/tree/9b7285e36b3546d4ebecde7e6280bc3fdd2c32b9) | 24 | 24 | 24 | 4 / 4 | 0 / 0 | 1 | 595 | 236 / 516 |
| [tmu-physicalai26/cup-stacking-r2](https://huggingface.co/datasets/tmu-physicalai26/cup-stacking-r2/tree/bf845344bf7512d236c35211f14d250185d58f94) | 27 | 27 | 26 | 17 / 7 | 0 / 0 | 8 | 595 | 236 / 516 |
| [DinoDitto/cup-stacking-r3b-hgdagger-it2](https://huggingface.co/datasets/DinoDitto/cup-stacking-r3b-hgdagger-it2/tree/e6b8e9286d4cab15fd28ddc4df114f8982dc1e6b) | 30 | 30 | 22 | 17 / 4 | 0 / 1 | 8 | 600 | 241 / 521 |
| [DinoDitto/cup-stacking-r1r2](https://huggingface.co/datasets/DinoDitto/cup-stacking-r1r2/tree/a8c9de8a17c19b1f0c1527effc5163e55f85c169) | 50 | 50 | 28 | 22 / 5 | 0 / 1 | 2 | 595 | 236 / 516 |
| [kantipTH/physical-ai26-cup-baseline-50](https://huggingface.co/datasets/kantipTH/physical-ai26-cup-baseline-50/tree/ad5e5435e014ef2ab0b0fa86a6a78f108e563a2a) | 50 | 50 | 50 | 8 / 7 | 0 / 0 | 2 | 595 | 236 / 516 |
| [kantipTH/physical-ai26-cup-broader-50](https://huggingface.co/datasets/kantipTH/physical-ai26-cup-broader-50/tree/5093dea5f046ea89b9b3b52310b4eb9b5277f29b) | 50 | 50 | 48 | 37 / 10 | 1 / 1 | 2 | 595 | 236 / 516 |
| [kantipTH/physical-ai26-cup-random-50-2](https://huggingface.co/datasets/kantipTH/physical-ai26-cup-random-50-2/tree/46ff261d6d9aeaf2bc0e2bc81f51a83bfd882c46) | 50 | 50 | 48 | 36 / 12 | 0 / 1 | 2 | 595 | 236 / 516 |
| [kantipTH/physical-ai26-cup-targeted-50-2](https://huggingface.co/datasets/kantipTH/physical-ai26-cup-targeted-50-2/tree/18721cedb665f32038495a627bec6b695975327f) | 50 | 50 | 48 | 33 / 12 | 0 / 2 | 2 | 595 | 236 / 516 |
| [physicalai26-123/cup_stacking_v1](https://huggingface.co/datasets/physicalai26-123/cup_stacking_v1/tree/1d19bda8fb91e46ce64b9a363cd291836fb88ac7) | 50 | 50 | 49 | 4 / 4 | 0 / 0 | 2 | 595 | 236 / 516 |
| [ianFeng/cup_stacking_r2](https://huggingface.co/datasets/ianFeng/cup_stacking_r2/tree/f1339183cb56163d7cf9de7b1d9f6c7474f3ef3d) | 63 | 63 | 58 | 39 / 12 | 0 / 4 | 9 | 595 | 236 / 516 |
| [Jonathanlin/taica-cup-stacking-recovery-v1](https://huggingface.co/datasets/Jonathanlin/taica-cup-stacking-recovery-v1/tree/f05bdb6b99d3e8dfcb1eb5c61599d645f0cbbb1c) | 76 | 62 | 61 | 14 / 8 | 0 / 1 | 7 | 595 | 236 / 516 |
| [Physical-AI-G3-2026-Fall/cup_stacking_4A](https://huggingface.co/datasets/Physical-AI-G3-2026-Fall/cup_stacking_4A/tree/72b4ed24f5349ec4c3253f1e91c28bb921e477f5) | 106 | 106 | 105 | 59 / 29 | 7 / 8 | 9 | 595 | 236 / 516 |
| [Physical-AI-G3-2026-Fall/cup_stacking_3](https://huggingface.co/datasets/Physical-AI-G3-2026-Fall/cup_stacking_3/tree/5bf0b8f79731f4e3262879b02eb3cacd1463cb40) | 121 | 121 | 119 | 40 / 32 | 12 / 12 | 9 | 835 | 376 / 726 |
| [DinoDitto/cup-stacking-r1r2r3abb2](https://huggingface.co/datasets/DinoDitto/cup-stacking-r1r2r3abb2/tree/eb966ef0c3bc91f650a8dbf8cbde0dd038cb68af) | 148 | 148 | 110 | 53 / 28 | 5 / 9 | 9 | 595 | 236 / 516 |
| [tmu-physicalai26/cup-stacking-r1](https://huggingface.co/datasets/tmu-physicalai26/cup-stacking-r1/tree/5b670910d324f2ab3815049138b17c9b635be81d) | 149 | 149 | 142 | 55 / 37 | 0 / 8 | 9 | 595 | 236 / 516 |
| [faikur/cup-stacking-v2.1](https://huggingface.co/datasets/faikur/cup-stacking-v2.1/tree/9d82e50f07131141ed52038e7bfbf8b36674eb0d) | 193 | 193 | 184 | 52 / 29 | 1 / 9 | 9 | 595 | 236 / 516 |
| [joewoo/cup-stacking-r4-outer](https://huggingface.co/datasets/joewoo/cup-stacking-r4-outer/tree/1c192f112c8e9b21c7aee46981469aedde030729) | 208 | 208 | 206 | 39 / 33 | 0 / 3 | 9 | 595 | 236 / 516 |
| [juby0223/cupstacking_sm_v3](https://huggingface.co/datasets/juby0223/cupstacking_sm_v3/tree/f6cab2885a981163f0ccb8610b532fb695c0bb96) | 217 | 192 | 205 | 62 / 50 | 0 / 14 | 2 | 595 | 236 / 516 |
| [YoyoWu/cup_stacking_v3](https://huggingface.co/datasets/YoyoWu/cup_stacking_v3/tree/e7d9b1d8fe1e977c32768219e209bf7bb7cda5e0) | 282 | 282 | 151 | 68 / 44 | 18 / 14 | 9 | 775 | 316 / 656 |
| [leolin65/cup-stacking-r3r4](https://huggingface.co/datasets/leolin65/cup-stacking-r3r4/tree/5cdf84509bd5bf9155496834da482b856b327d72) | 386 | 386 | 374 | 63 / 52 | 0 / 14 | 9 | 595 | 236 / 516 |
| [Raymond0330/cup_stacking_iter2](https://huggingface.co/datasets/Raymond0330/cup_stacking_iter2/tree/807daaba2547110d732870ba279e9cc955392179) | 402 | 402 | 204 | 71 / 63 | 22 / 22 | 9 | 775 | 316 / 696 |
| [DanielDo211/cup-stacking-v11-full](https://huggingface.co/datasets/DanielDo211/cup-stacking-v11-full/tree/dc9b1862b09d2f54183c4f7cb75a82136256ab6f) | 417 | 417 | 344 | 79 / 74 | 33 / 36 | 9 | 790 | 315 / 734 |
| [leolin65/cup-stacking-b2-balanced](https://huggingface.co/datasets/leolin65/cup-stacking-b2-balanced/tree/5e41280ed14831ac9c68f1d6f8d42fadfa322ef4) | 500 | 386 | 479 | 63 / 58 | 0 / 24 | 9 | 595 | 236 / 516 |
| [Qian0203/cup_stacking_r123b](https://huggingface.co/datasets/Qian0203/cup_stacking_r123b/tree/8d7522b03842839d0beb07cb2f014493c467840e) | 538 | 538 | 514 | 75 / 69 | 27 / 31 | 9 | 595 | 236 / 516 |
| [LunLi/cup_stacking_r7](https://huggingface.co/datasets/LunLi/cup_stacking_r7/tree/9a73e41bf80cd897364c78e7e4d878f90e6b0255) | 1185 | 1185 | 196 | 72 / 54 | 37 / 31 | 9 | 629 | 241 / 581 |

## 重算

從工作區根目錄執行。需本組四份原始資料和課程環境。公開資料只存暫存目錄，快取不存在時加上 `--fetch` 下載固定版本數值檔（約 331 MB），不下載影片。若版本不可取，保留既有明細，記錄缺檔。

```bash
physical-ai26-course-project/.venv/bin/python -I offline-checks/hf_cup_audit.py --fetch --output /tmp/hf-comparison.json
cmp /tmp/hf-comparison.json experiment_records/hf_20261220/comparison.json
```

[研究規劃](../../CUP_STACKING_PROPOSAL.md) · [執行與驗收](../../P5_RUNBOOK.md)
