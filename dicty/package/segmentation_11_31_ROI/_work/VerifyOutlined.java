import ij.ImagePlus;
import ij.gui.Overlay;
import ij.gui.Roi;
import ij.io.FileSaver;
import ij.plugin.FileInfoVirtualStack;
import java.awt.Color;

public class VerifyOutlined {
  public static void main(String[] a) throws Exception {
    String path=a[0];int w=Integer.parseInt(a[1]),h=Integer.parseInt(a[2]),nz=Integer.parseInt(a[3]),nt=Integer.parseInt(a[4]),n=Integer.parseInt(a[5]);
    double xy=Double.parseDouble(a[6]),ox=Double.parseDouble(a[7]),oy=Double.parseDouble(a[8]);
    ImagePlus im=FileInfoVirtualStack.openVirtual(path);
    if(im==null||im.getWidth()!=w||im.getHeight()!=h||im.getBitDepth()!=16||im.getNChannels()!=1||im.getNSlices()!=nz||im.getNFrames()!=nt)
      throw new IllegalStateException("ImageJ geometry or bit depth mismatch");
    var cal=im.getCalibration();
    if(Math.abs(cal.pixelWidth-xy)>1e-8||Math.abs(cal.pixelHeight-xy)>1e-8||Math.abs(cal.pixelDepth-1)>1e-8||Math.abs(cal.frameInterval-140)>1e-8||Math.abs(cal.xOrigin-ox)>1e-8||Math.abs(cal.yOrigin-oy)>1e-8)
      throw new IllegalStateException("ImageJ physical calibration or crop origin mismatch: "+cal);
    Overlay overlay=im.getOverlay();if(overlay==null||overlay.size()!=n)throw new IllegalStateException("ImageJ did not restore all overlay ROIs");
    int expectedGlobal=a.length>10?Integer.parseInt(a[10]):1;
    int global=0,cyan=0,amber=0;
    for(Roi r:overlay.toArray()){
      if(r.getFillColor()!=null)throw new IllegalStateException("Unexpected filled mask");
      if(r.getName().equals("User_whole_sample_ROI")){
        global++;if(!Color.white.equals(r.getStrokeColor())||r.getPosition()!=0||r.getZPosition()!=0||r.getTPosition()!=0)throw new IllegalStateException("User ROI not global/white");
      }else{
        if(r.getZPosition()<1||r.getZPosition()>nz||r.getTPosition()<1||r.getTPosition()>nt)throw new IllegalStateException("Contour assigned to incorrect Z/T");
        if(r.getStrokeColor().getRGB()==0xff23f3dd && r.getName().startsWith("Segmentation_"))cyan++;else throw new IllegalStateException("Segmentation must use a single cyan contour style");
      }
    }
    if(global!=expectedGlobal||cyan!=n-expectedGlobal)throw new IllegalStateException("Unexpected whole-sample ROI or missing segmentation overlays");
    im.setPosition(1,Math.min(136,nz),1);
    ImagePlus flat=im.flatten();
    if(flat==null||flat.getBitDepth()!=24||!new FileSaver(flat).saveAsPng(a[9]))throw new IllegalStateException("ImageJ overlay rendering failed");
    java.nio.file.Files.writeString(java.nio.file.Path.of(a[9]+".verified.txt"),"IMAGEJ_OVERLAY_VERIFIED "+w+"x"+h+" Z="+nz+" T="+nt+" raw16; overlays="+n+" cyan="+cyan+" amber="+amber+" whiteROI="+global+"\n");
    System.out.println("IMAGEJ_OVERLAY_VERIFIED "+w+"x"+h+" Z="+nz+" T="+nt+" raw16; overlays="+n+" cyan="+cyan+" amber="+amber+" whiteROI="+global);
    im.close();flat.close();
  }
}
