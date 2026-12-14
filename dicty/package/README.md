# 26110，第11–30幀：互動頁面、TIFF、點雲、軌跡與程式碼

請先將整包解壓到D槽，再開啟下列兩個檔案；兩個HTML皆可離線使用：
- pointcloud_11_30/26110_pointcloud_11_30.html
- btrack_11_30/26110_btrack_11_30.html

## TIFF

segmentation_11_31_ROI/Ch2及Ch3中的`*_raw16_maskROI.tif`為原始16-bit影像加青色分割輪廓，每通道7檔，共14檔；最後一組29–30為2幀。各通道labels/另外有7個mask ID TIFF。保留所有269個Z層，XY原生像素只裁到固定ROI矩形外加16pixel。整隻ROI外框不顯示。

在Fiji使用File > Import > TIFF Virtual Stack...開啟主TIFF，再使用Image > Overlay > Show Overlay；也可執行Open_any_TIFF_with_outlines.ijm選檔。一般File > Open在本機版本可能漏載壓縮TIFF的框線。資料夾名11_31為歷史命名，本包範圍僅原始11–30幀。

## 座標與資料

Ch2綠、Ch3紅；XY=0.51953125µm、Z=1µm，每幀140秒。輸出裁切原生YX起點為(192,267)，影像為834×644pixel。點雲使用原生全圖座標與voxel中心校正，單位µm，每點為一個3D分割mask的幾何質心；mask ID於各幀、各通道獨立。

- pointcloud_11_30/：49996個分割質心的CSV、NPZ、JSON，以及20份逐幀彩色PLY。
- btrack_11_30/：逐點track ID、軌跡摘要、連結、JSON/NPZ、分通道HDF5、參數和檢查報告；預測補點另外存放。
- segmentation_11_31_ROI/_work/：40份原生mask物件與統計，可依原始幀、通道與local ID回查；不含大型濾波快取。
- OT_ROI_v1/：沿用的ROI polygon、二維mask與校正。
- code/：套件版本、交付介面的可重建模板、重建方式與封裝程式；各流程的原始Python/Java/ImageJ macro也保留在相應資料夾。

詳細方法與檢查結果見各資料夾README與QA。MANIFEST.json列出每個檔案的大小與SHA-256；可執行`python VERIFY_PACKAGE.py`核對解壓結果。
