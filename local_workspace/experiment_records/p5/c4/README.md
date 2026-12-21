# C4｜ACT 備份與 CUDA 推論驗收通過

[驗收紀錄](inference.log) · [檢查腳本](../../../p5c/check_c4.py) · [C3 資料](../c3/README.md)

Glows.ai 正式訓練 56,170 步，時間 36:33。seed 123、batch 4、workers 4、學習率與 backbone 均為 1e-5、無影像增強。112 筆 loss 皆為有限值，最後一筆 0.044。完整清單 56 項、最終模型清單 8 項均符合本機檔案及 SHA256。五份模型權重、前後處理、AdamW 步數和 RNG 檔案通過。未實際續訓。

本機 RTX 5070 Ti。每份模型使用正式資料零起算索引 0、5、25、49 的首末幀，輸入 front、wrist、關節狀態與 task。五份 C4 與 V5 056170 分別嚴格載入，8 次 CUDA 推論均得到有限值，形狀 (1, 100, 8)。本次可釋放 VM。未執行 Isaac Sim 策略評估。

C5 沿用既定的 056170 做一次 50 對評估。保留其他步數供備查。模型位置從工作區根目錄起算。

- C1 位於 `glows-results/p5c/physical-ai26-course-project/outputs/train/cup_p5c_recovery/checkpoints/056170/pretrained_model`
- V5 位於 `physical-ai26-course-project/outputs/train/cup_v5_eval/checkpoints/056170/pretrained_model`
