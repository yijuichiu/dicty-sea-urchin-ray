# 程式碼與重建

目前兩個互動頁面的完整程式碼位於各HTML；code/ui_snapshots/另保存與交付版本逐位元相同的可重建模板，包含後續介面調整。

執行`python code/rebuild_html.py`，可從包內JSON及原版Plotly JS重建兩個HTML，不需另安裝Python套件或讀取原始顯微影像；原始換行格式亦會保留。

原始流程程式一併保留：
- segmentation_11_31_ROI/segment_worker.py、run_segmentation.py：原生3D分割；frozen依賴位於ch3_native_segmentation_tp10_12/_work/segment26110.py。
- segmentation_11_31_ROI/outline_export.py、run_exports.py：原圖、mask和ImageJ輪廓輸出；_work/VerifyOutlined.java為ImageJ讀回檢查。
- pointcloud_11_30/build_pointcloud.py、refresh_viewer.py、verify_viewer.py：點雲、介面與檢查。
- btrack_11_30/run_tracking.py、build_viewer.py、verify_tracking.py：btrack、介面與檢查；參數位於Ch2/Ch3和calibration_Ch*.json。

點雲可從所附40份objects.pkl和result.json重新建立；tracking可從點雲CSV及requirements_tracking.txt所列環境重新執行。btrack原運行環境與DLL校驗碼見runtime_versions.json。

從頭重新分割需要原始全幅ch-2/ch-3 TIFF。此包的影像為原生ROI矩形裁切；原始分割腳本按全幅檔案的命名／位置讀取。ImageJ驗證另需Fiji/ImageJ1.54p與JDK21，JAVA/JAR路徑須依安裝位置調整。原始工作站檢查腳本中的瀏覽器和資料絕對路徑也須相應調整。

package_bundle.py是本次封裝程式；VERIFY_PACKAGE.py可獨立核對解壓後全部檔案SHA-256。
