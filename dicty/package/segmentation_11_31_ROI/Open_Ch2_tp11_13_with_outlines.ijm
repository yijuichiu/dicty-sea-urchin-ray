// Use ImageJ's native virtual TIFF reader, which restores embedded overlays.
run("TIFF Virtual Stack...", "open=[D:/CellSorting_Ray/26110/segmentation_11_31_ROI/Ch2/26110_Ch2_tp11_13_nativeROI_raw16_maskROI.tif]");
Stack.setPosition(1, 120, 1);
run("Show Overlay");
