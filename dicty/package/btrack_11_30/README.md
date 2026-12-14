# Brack of dicty point clouds

開啟 `26110_btrack_11_30.html`。頁面含 Plotly 與全部資料，可離線使用。
播放／時間軸涵蓋原始第11–30幀，介面顯示為 Frame 0–19，每幀140秒，總長44分20秒。
Ch2 綠色、Ch3 紅色，XYZ 使用原生校正後的 µm 座標與等比例軸。
點選一個點可查看完整軌跡，滑鼠拖曳旋轉、滾輪縮放。
可切換通道、尾跡長度、軌跡線最少點數及補點顯示；Point size 可調整0.05–6。
整隻 ROI 外框不顯示。

## 結果

| 通道 | 原始點數 | 有 track ID 的點 | 軌跡數 |
|---|---:|---:|---:|
| Ch2 | 12022 | 12022 | 1865 |
| Ch3 | 37974 | 37968 | 4749 |

合計 6614 條軌跡；4431 條含至少3個實測點，
726 條在全部20幀都有實測點。
所有49996個原始點均保留；49990點有 track ID，Ch3的6個未連結點使用 `btrack_id=-1`、空白 track key，並以灰色顯示。
軌跡總數包含單點及短軌跡，不能視為整段影像中的生物細胞總數。

## 方法與範圍

- btrack 0.7.0 原生 Windows DLL；Ch2、Ch3 分開執行，僅使用3D質心位置。
- 先以第11–15幀執行 motion-only 檢查，再對完整20幀執行 Bayesian linking 與 GLPK 全域最佳化；兩通道皆回報 optimal。
- 6維 constant-velocity Kalman model；模型時間步長1代表140秒。
- 量測誤差假設 sigma=(1,1,1.5) µm；獨立軸加速度雜訊 sigma=1.5 µm/frame²。這些是本次初始模型假設，沒有人工真值校準。
- max_lost=2；全域連結時間 bin=3幀。允許軌跡起止與短暫缺點，不推斷分裂或合併。
- APPROXIMATE 模式；搜尋半徑 Ch2=14µm、Ch3=10µm，由相鄰幀 mutual-NN 位移q99的1.5倍向上取整，限制於10–20µm。
- Ch3另做 EXACT motion-only 複核，仍有8點未回傳；正式交付保留上述近似模式的結果與6個未連結點。詳細複核指標位於 `_work/Ch3_exact_diagnostic.json`。
- 輸出每個觀測點的座標與原始 mask ID；預測補點另外存放，不計入原始點數。
- 本次只做自動質心追蹤，沒有人工真值或 ID-switch 準確率驗證。

## 檔案

- `26110_btrack_11_30_tracked_points.csv`：完整49996點及 track ID／狀態，可依原始幀、通道與 local_segmentation_id 回查 mask。
- `26110_btrack_11_30_tracks_summary.csv`：每軌跡起止、實測點數、補點數、路徑長、淨位移及速度。
- `26110_btrack_11_30_links_review.csv`：43376個觀測點連結，其中5000個有幾何檢查標記。
- `Ch2/`、`Ch3/`：各通道 CSV、btrack 原生 HDF5、參數 JSON、初始 tracklets 與品質報告。
- `Ch*/26110_Ch*_gap_predictions.csv`：預測補點，與觀測點分開。
- `26110_btrack_11_30.npz`：完整觀測點及指派結果，無 Python pickle。
- `TRACKING_QA.json`：追蹤摘要與來源雜湊；`DELIVERY_QA.json`：獨立資料及離線頁面檢查。

`review_needed` 是幾何檢查提示：缺幀連結、下一幀並非最近點、兩個候選距離差小於1µm，或每幀位移超過 mutual-NN q99。
這些提示不是 btrack posterior probability，也不是人工判定的錯誤。

## 重現

Python環境：`D:/CellSorting_Ray/_envs/btrack/Scripts/python.exe`。
以此 Python 執行 `run_tracking.py`、`build_viewer.py`、`verify_tracking.py`。
輸入檔：`../pointcloud_11_30/26110_pointcloud_11_30.csv`；SHA256：`efdca167f0bfc68bda02cef43d2a4590b37f079a9a18e15c84aab41c85245ed7`。

官方文件：[範例](https://btrack.readthedocs.io/en/stable/user_guide/simple_example.html)、
[參數](https://btrack.readthedocs.io/en/stable/user_guide/configuration.html)、
[大型資料](https://btrack.readthedocs.io/en/stable/user_guide/large_datasets.html)。
