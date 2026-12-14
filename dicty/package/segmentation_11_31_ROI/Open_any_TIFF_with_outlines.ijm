// Run inside Fiji; the native virtual TIFF reader restores embedded overlays.
path = File.openDialog("Choose a *_raw16_maskROI.tif file");
if (path == "") exit();
run("TIFF Virtual Stack...", "open=[" + path + "]");
run("Show Overlay");
