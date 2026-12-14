# 在 Fiji 顯示原圖上的細胞輪廓

原始 `Ch2/`、`Ch3/` 中的 `*_raw16_maskROI.tif` 已內嵌輪廓，
但本機 ImageJ 1.54p 的一般 TIFF 堆疊讀取路徑會漏載這批壓縮 TIFF 的 overlay。
這不是選錯檔案，也不是細胞輪廓不存在。

請在 Fiji 使用 **File > Import > TIFF Virtual Stack...** 選擇 TIFF。
若曾隱藏 overlay，再使用 **Image > Overlay > Show Overlay**。
青色為細胞切割輪廓；依使用者要求，不顯示整隻 ROI 外框。
Z、時間滑桿可照常切換；原始 16-bit 強度不變。

也可在 Fiji 執行 `Open_any_TIFF_with_outlines.ijm`，再選擇任一輸出 TIFF。
`Open_Ch2_tp11_13_with_outlines.ijm` 直接開啟 Ch2 的 tp11–13。

`Ch2/Fiji_native_open/` 內另有未壓縮、連續存放的相容副本，
用於驗證一般 File > Open 的 overlay 讀取；其檔案較大，
每一頁原始像素與內嵌 overlay 都會逐一比對。
