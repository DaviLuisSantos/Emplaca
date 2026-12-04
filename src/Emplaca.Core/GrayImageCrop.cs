namespace Emplaca.Core;

/// <summary>Cropping helpers for <see cref="GrayImage"/>.</summary>
public static class GrayImageCrop
{
    /// <summary>
    /// Crops <paramref name="box"/> out of <paramref name="frame"/>, grown by <paramref name="margin"/> (a fraction of the box
    /// width/height on each side) and clamped to the frame. Returns false when nothing of the box lies inside the frame.
    /// </summary>
    public static bool TryCrop(this GrayImage frame, PlateDetection box, float margin, out GrayImage crop)
    {
        crop = default;
        if (frame.IsEmpty) return false;

        var left = (int)Math.Floor(box.X - box.Width * margin);
        var top = (int)Math.Floor(box.Y - box.Height * margin);
        var right = (int)Math.Ceiling(box.Right + box.Width * margin);
        var bottom = (int)Math.Ceiling(box.Bottom + box.Height * margin);

        left = Math.Max(left, 0);
        top = Math.Max(top, 0);
        right = Math.Min(right, frame.Width);
        bottom = Math.Min(bottom, frame.Height);
        if (right <= left || bottom <= top) return false;

        var width = right - left;
        var height = bottom - top;
        var pixels = new byte[width * height];
        for (var row = 0; row < height; row++)
        {
            Buffer.BlockCopy(frame.Pixels, (top + row) * frame.Width + left, pixels, row * width, width);
        }

        crop = new GrayImage(pixels, width, height);
        return true;
    }
}
