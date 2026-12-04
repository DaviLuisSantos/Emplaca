using Emplaca.Core;
using SkiaSharp;

namespace Emplaca.Cli;

/// <summary>Image files -> <see cref="GrayImage"/>. This is the only place the CLI touches an imaging library.</summary>
internal static class ImageLoader
{
    private static readonly HashSet<string> Extensions = new(StringComparer.OrdinalIgnoreCase)
    {
        ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif",
    };

    public static bool IsImage(string path) => Extensions.Contains(Path.GetExtension(path));

    public static GrayImage Load(string path)
    {
        using var bitmap = SKBitmap.Decode(path) ?? throw new InvalidDataException($"Cannot decode image '{path}'.");
        return ToGray(bitmap);
    }

    private static GrayImage ToGray(SKBitmap source)
    {
        // Bgra8888 is the same byte layout on every platform Skia targets here, so the conversion below is deterministic.
        using var bitmap = source.ColorType == SKColorType.Bgra8888 ? source.Copy() : source.Copy(SKColorType.Bgra8888);
        var bytes = bitmap.GetPixelSpan();
        var width = bitmap.Width;
        var height = bitmap.Height;
        var stride = bitmap.RowBytes;
        var alphaIsPremultiplied = bitmap.AlphaType == SKAlphaType.Premul;

        var pixels = new byte[width * height];
        for (var y = 0; y < height; y++)
        {
            var row = bytes.Slice(y * stride, width * 4);
            for (var x = 0; x < width; x++)
            {
                var b = row[x * 4];
                var g = row[x * 4 + 1];
                var r = row[x * 4 + 2];
                if (alphaIsPremultiplied && row[x * 4 + 3] is var a && a is > 0 and < 255)
                {
                    // Un-premultiply so semi-transparent pixels keep their colour (Skia stores them scaled by alpha).
                    b = Unpremultiply(b, a);
                    g = Unpremultiply(g, a);
                    r = Unpremultiply(r, a);
                }
                pixels[y * width + x] = Luma(r, g, b);
            }
        }
        return new GrayImage(pixels, width, height);
    }

    private static byte Unpremultiply(byte value, byte alpha) => (byte)Math.Min(255, value * 255 / alpha);

    /// <summary>ITU-R BT.601 luma with OpenCV's fixed-point weights (cv2.COLOR_RGB2GRAY), the conversion used in training.</summary>
    internal static byte Luma(byte r, byte g, byte b) => (byte)((r * 4899 + g * 9617 + b * 1868 + 8192) >> 14);
}
