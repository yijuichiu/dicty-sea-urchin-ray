# 26110，原始第11–30幀，3D分割輪廓

紅色Ch3、綠色Ch2分開，共20個時間點／40個通道體積，第31幀已取消。使用固定參數的3D watershed方法、原生格點濾波與分組MIP種子支持，並以使用者先前畫的整隻ROI限制分割範圍。每幀獨立編號，尚未做逐細胞tracking。

每通道共7組：11–13、14–16、17–19、20–22、23–25、26–28、29–30。主檔名以`_raw16_maskROI.tif`結尾。在 Fiji 使用 File > Import > TIFF Virtual Stack... 開啟，以確實載入內嵌的細胞輪廓。每檔保留269個原始Z層與3個時間點，最後一組是2個時間點；只有一個16-bit原始訊號通道。細胞輪廓是可開關的ImageJ overlay，不會改寫影像強度。Image > Overlay > Hide Overlay 可暫時隱藏輪廓。

- 青色：所有分割輪廓統一使用此樣式，不另分類。

依使用者要求，不顯示整隻 ROI 外框。原本 ROI 仍用於限定切割計算範圍。

不做6µm粗粒化或時間內插。像素大小XY=0.51953125µm、Z=1µm、時間間隔140秒。XY只裁到原ROI bounding box外加16pixel的矩形；原始像素逐值保留，原生座標偏移寫入校正及metadata。原始檔不變。

各通道`labels/`另存分割ID TIFF，各幀獨立編號；`*_cells.csv`列出原生座標與體素數。`*_checks.json`記錄像素、overlay內容、實際ImageJ讀取、XYZ／時間校正與原始來源未變的核對；`*_preview_Z136.png`由ImageJ實際渲染。

所有計算與暫存位於D槽。OT求解維持暫停。完成後的檔案清單為TIFF_manifest.csv，總檢查報告為FINAL_QA.json。
